import os, cv2, math, random, numpy as np, pandas as pd
from collections import Counter
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.cuda.amp import autocast, GradScaler
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms, models
import editdistance

# ---------------------------
# Repro + cuDNN speed
# ---------------------------
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True
def set_seed(sd=42):
    random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)
set_seed(1234)

# ---------------------------
# Resize keep height + right padding (neutral gray)
# ---------------------------
def resize_keep_h_pad(img_rgb: np.ndarray, target_h=96, max_w=512, pad_value=128):
    h0, w0 = img_rgb.shape[:2]
    scale = target_h / float(h0)
    new_w = max(1, min(max_w, int(round(w0 * scale))))
    img = cv2.resize(img_rgb, (new_w, target_h), interpolation=cv2.INTER_LINEAR)
    if new_w < max_w:
        pad = np.ones((target_h, max_w - new_w, 3), dtype=np.uint8) * pad_value
        img = np.concatenate([img, pad], axis=1)
    return Image.fromarray(img), new_w

# ---------------------------
# Dataset (light, CPU side)
# ---------------------------
class PlateDataset(Dataset):
    def __init__(self, csv_file, vocab, target_h=96, max_w=512, train=True, img_dir="src2/resized_plates"):
        self.df = pd.read_csv(csv_file)
        self.vocab = vocab
        self.char2idx = {c:i for i,c in enumerate(vocab)}
        self.idx2char = {i:c for i,c in enumerate(vocab)}
        self.target_h, self.max_w = target_h, max_w
        self.train = train
        self.img_dir = img_dir   # <-- base folder for images

        # CPU transforms only (normalization happens here)
        self.tx = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

    def __len__(self): return len(self.df)

    def text_to_seq(self, text):
        return torch.tensor(
            [self.char2idx['<sos>']] +
            [self.char2idx[c] for c in str(text) if c in self.char2idx] +
            [self.char2idx['<eos>']], dtype=torch.long
        )

    def seq_to_text(self, seq):
        out=[]
        for i in seq:
            i=int(i)
            if i==self.char2idx['<eos>']: break
            if i not in (self.char2idx['<sos>'], self.char2idx['<pad>']):
                out.append(self.idx2char[i])
        return "".join(out)

    def _augment_pil(self, pil):
        # Cheap but effective robustness: jpeg, blur, jitter, slight affine
        if random.random()<0.35:
            from io import BytesIO
            buf=BytesIO(); pil.save(buf, format='JPEG', quality=random.randint(35,90))
            buf.seek(0); pil=Image.open(buf).convert('RGB')
        if random.random()<0.25:
            pil = pil.filter(Image.Filter.GaussianBlur(random.uniform(0.0,1.2)))
        if random.random()<0.35:
            pil = transforms.ColorJitter(0.3,0.3,0.1,0.05)(pil)
        if random.random()<0.25:
            pil = transforms.RandomAffine(degrees=2, translate=(0.02,0.02), scale=(0.95,1.05), shear=2)(pil)
        # downscale-upscale simulate tiny plates (no extra runtime at inference)
        if random.random()<0.45:
            w,h = pil.size; f = random.uniform(0.35,0.85)
            pil = pil.resize((max(1,int(w*f)), max(1,int(h*f))), resample=Image.BILINEAR)
            pil = pil.resize((w,h), resample=Image.BILINEAR)
        return pil

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # 👇 use image_name column
        img_path = os.path.join(self.img_dir, row["image_name"])

        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ Missing: {img_path}")
            img = np.zeros((self.target_h, self.max_w, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # resize + pad
        pil, _ = resize_keep_h_pad(img, self.target_h, self.max_w)
        tx = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])
        img_t = tx(pil)

        # 👇 use license_plate column
        text = row["license_plate"]
        seq = self.text_to_seq(text)
        # 👇 Print every 500th image processed
        if idx % 500 == 0:
            print(f"📸 Processing {img_path} -> {text}")
        return img_t, seq, text

def collate_fn(batch):
    imgs, seqs, texts = zip(*batch)
    imgs = torch.stack(imgs)
    seqs = pad_sequence(seqs, batch_first=True, padding_value=0)
    return imgs, seqs, texts

# ---------------------------
# SR block (enhancement-only, no scale change) — fast & trainable
# ---------------------------
class SRLite(nn.Module):
    """
    Tiny residual enhancement net (≈0.15M params).
    Works like a learnable sharpen/denoise pre-net. No explicit upscaling to keep latency tiny.
    """
    def __init__(self, in_ch=3, feat=32, num_blocks=4):
        super().__init__()
        self.head = nn.Conv2d(in_ch, feat, 3, padding=1)
        blocks=[]
        for _ in range(num_blocks):
            blocks += [
                nn.Conv2d(feat, feat, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(feat, feat, 3, padding=1),
                nn.Identity()
            ]
        self.body = nn.Sequential(*blocks)
        self.tail = nn.Conv2d(feat, in_ch, 3, padding=1)

    def forward(self, x):
        y = self.head(x)
        b = y
        # 4 residual mini-blocks
        for i in range(0, len(self.body), 4):
            r = self.body[i+2](self.body[i+1](self.body[i](b)))
            b = b + r
        out = self.tail(b)
        return torch.clamp(x + out, -5.0, 5.0)  # residual refine

# ---------------------------
# FastPlateOCR: SR -> MobileNetV3 (features) -> seq tokens -> Transformer decoder
# ---------------------------
class FastPlateOCR(nn.Module):
    def __init__(self, vocab_size, hidden_dim=192, nheads=4, nlayers=3, pretrained=True):
        super().__init__()
        self.sr = SRLite(in_ch=3, feat=32, num_blocks=4)   # fast SR enhancement
        mb = models.mobilenet_v3_small(pretrained=pretrained).features
        self.backbone = mb
        # last channel count for mobilenet_v3_small
        self.out_ch = 576
        # cheap conv head + width-preserving tokens
        self.conv_head = nn.Sequential(
            nn.Conv2d(self.out_ch, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.proj = nn.Linear(256, hidden_dim)
        dec_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=nheads, dim_feedforward=hidden_dim*2, dropout=0.1, batch_first=False)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=nlayers)
        self.embed = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def encode_to_tokens(self, imgs):
        # imgs: [B,3,H,W], assume normalized
        x = self.sr(imgs)                    # SR enhancement (GPU)
        f = self.backbone(x)                 # [B,C,H',W']
        f = self.conv_head(f)                # [B,256,H',W']
        f = f.mean(dim=2)                    # height average -> [B,256,W']
        f = f.permute(2,0,1)                 # [W',B,256] tokens along width
        tokens = self.proj(f)                # [W',B,H]
        return tokens

    def forward(self, imgs, tgt_seq):
        memory = self.encode_to_tokens(imgs)                     # [S,B,H]
        tgt = self.embed(tgt_seq).permute(1,0,2)                 # [T,B,H]
        out = self.decoder(tgt, memory)                          # [T,B,H]
        logits = self.fc(out).permute(1,0,2)                     # [B,T,V]
        return logits

    @torch.no_grad()
    def beam_decode(self, img, sos_idx=1, eos_idx=2, beam_width=5, max_len=16, device=None, alpha=0.7):
        """
        Fast GPU beam search for ONE image tensor [3,H,W].
        """
        dev = device if device is not None else next(self.parameters()).device
        self.eval()
        img = img.unsqueeze(0).to(dev)                            # [1,3,H,W]
        memory = self.encode_to_tokens(img)                       # [S,1,H]

        beams = [(torch.tensor([sos_idx], device=dev, dtype=torch.long), 0.0)]
        completed = []

        for _ in range(max_len):
            cand_seqs = []
            # build a stacked target for all active beams (GPU)
            if len(beams)==0: break
            tgt_lens = [len(b[0]) for b in beams]
            maxL = max(tgt_lens)
            pad = 0
            tgt_batch = torch.full((len(beams), maxL), pad, dtype=torch.long, device=dev)
            for i,(seq,score) in enumerate(beams):
                tgt_batch[i,:len(seq)] = seq
            tgt_emb = self.embed(tgt_batch).permute(1,0,2)        # [L,B,H]
            dec_out = self.decoder(tgt_emb, memory.repeat(1,len(beams),1))  # [L,B,H]
            last = dec_out[-1]                                     # [B,H]
            logits = self.fc(last)                                 # [B,V]
            logp = F.log_softmax(logits, dim=-1)                   # [B,V]
            topk_logp, topk_idx = torch.topk(logp, k=beam_width, dim=-1)     # both [B,K]

            new_beams = []
            for i,(seq,score) in enumerate(beams):
                if seq[-1].item()==eos_idx:
                    completed.append((seq, score))
                    continue
                for k in range(beam_width):
                    tok = topk_idx[i,k]
                    sc = score + float(topk_logp[i,k])
                    new_beams.append((torch.cat([seq, tok.view(1)]), sc))

            if len(new_beams)==0: break
            # length-normalized top-K
            scored=[]
            for s,sc in new_beams:
                ln = (len(s)**alpha)
                scored.append((s, sc/ln))
            scored.sort(key=lambda x:x[1], reverse=True)
            beams = scored[:beam_width]

            # early stop if all ended
            if all(b[0][-1].item()==eos_idx for b in beams): break

        final = completed + beams
        final.sort(key=lambda x:x[1], reverse=True)
        best = final[0][0]
        return best.tolist()

# ---------------------------
# Metrics
# ---------------------------
def cer(ref, hyp):
    return editdistance.eval(ref, hyp) / max(1, len(ref))

@torch.no_grad()
def validate(model, loader, dataset, device, beam_width=5):
    model.eval()
    tot_cer, tot_exact, n = 0.0, 0, 0
    for imgs, _, texts in loader:
        imgs = imgs.to(device)
        for i in range(imgs.size(0)):
            ids = model.beam_decode(imgs[i], beam_width=beam_width, device=device)
            pred = dataset.seq_to_text(ids)
            gt = texts[i]
            tot_cer += cer(gt, pred)
            tot_exact += (gt == pred)
            n += 1
    if n==0: return 0.0, 0.0
    return tot_cer/n, tot_exact/n

# ---------------------------
# Optional: Exponential Moving Average (stabilizes validation)
# ---------------------------
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay=decay
        self.shadow={k:v.clone().detach() for k,v in model.state_dict().items() if v.dtype.is_floating_point}
    def update(self, model):
        with torch.no_grad():
            for k,v in model.state_dict().items():
                if k in self.shadow and v.dtype.is_floating_point:
                    self.shadow[k].mul_(self.decay).add_(v*(1-self.decay))
    def store(self, model):
        self.backup={k:v.clone() for k,v in model.state_dict().items()}
    def load(self, model):
        model.load_state_dict(self.shadow, strict=False)
    def restore(self, model):
        model.load_state_dict(self.backup, strict=False)

# ---------------------------
# Train
# ---------------------------
def train_fastplateocr(csv_file, epochs=20, batch_size=32, beam_width=5,
                       target_h=96, max_w=512, lr=1e-4, use_ema=True,img_dir="src2/resized_plates"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    vocab = ['<pad>','<sos>','<eos>'] + [chr(i) for i in range(65,91)] + [str(i) for i in range(10)]
    train_ds = PlateDataset(csv_file, vocab, target_h=target_h, max_w=max_w, train=True,img_dir="src2/resized_plates")
    val_ds   = PlateDataset(csv_file, vocab, target_h=target_h, max_w=max_w, train=False,img_dir="src2/resized_plates")

    # 90/10 split
    n = len(train_ds)
    tr_n = int(0.9*n)
    va_n = n - tr_n
    train_ds, _val_full = random_split(train_ds, [tr_n, va_n])
    # use non-aug val dataset
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)
    train_loader=DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn)

    model = FastPlateOCR(vocab_size=len(vocab), pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1,epochs))
    scaler = GradScaler()
    ema = EMA(model, decay=0.999) if use_ema else None

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for imgs, seqs, _ in train_loader:
            imgs, seqs = imgs.to(device, non_blocking=True), seqs.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast():
                logits = model(imgs, seqs[:, :-1])                             # [B,T-1,V]
                V = logits.size(-1)
                loss = F.cross_entropy(logits.reshape(-1, V), seqs[:, 1:].reshape(-1), ignore_index=0, label_smoothing=0.05)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            running += loss.item()
            if ema: ema.update(model)
        sched.step()

        # Validate (EMA weights if enabled)
        if ema:
            ema.store(model); ema.load(model)
        val_cer, val_acc = validate(model, val_loader, val_ds, device, beam_width=beam_width)
        if ema:
            ema.restore(model)

        print(f"Epoch {epoch+1}/{epochs} | loss {running/max(1,len(train_loader)):.4f} | CER {val_cer:.3f} | Acc {val_acc:.3f} | lr {sched.get_last_lr()[0]:.6f}")

    # Save final (EMA if used)
    if ema:
        ema.load(model)
    torch.save(model.state_dict(), "fastplateocr_pro.pth")
    print("✅ Saved fastplateocr_pro.pth")
    return model, vocab

# ---------------------------
# Inference helper (single image)
# ---------------------------
@torch.no_grad()
def infer_single(img_path, model, vocab, device, beam_width=5, target_h=96, max_w=512):
    ds_dummy = PlateDataset.__new__(PlateDataset)  # tiny trick to reuse seq_to_text
    ds_dummy.vocab=vocab
    ds_dummy.char2idx = {c:i for i,c in enumerate(vocab)}
    ds_dummy.idx2char = {i:c for i,c in enumerate(vocab)}
    # prep
    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    pil,_ = resize_keep_h_pad(img, target_h=target_h, max_w=max_w)
    tx = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    img_t = tx(pil).to(device)
    ids = model.beam_decode(img_t, beam_width=beam_width, device=device)
    pred = ds_dummy.seq_to_text(ids)
    return pred

if __name__ == "__main__":
    # Example:
    model, vocab = train_fastplateocr("src2/image_data.csv", epochs=20, batch_size=32, beam_width=5, img_dir="src2/resized_plates")
    # pass
