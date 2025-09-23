// Gallery Filters and Grouping
// This script adds filtering by date and track_id to the gallery images view

function getUniqueDates(images) {
    const dates = new Set();
    images.forEach(img => {
        if (img.timestamp && img.timestamp !== 'Unknown') {
            const date = img.timestamp.split('-')[0];
            dates.add(date);
        }
    });
    return Array.from(dates).sort();
}

function getUniqueTrackIds(images) {
    const ids = new Set();
    images.forEach(img => {
        if (img.track_id) ids.add(img.track_id);
    });
    return Array.from(ids).sort((a, b) => a - b);
}

function renderFilters(images, onFilter) {
    const filterBar = document.getElementById('gallery-filters');
    if (!filterBar) return;
    filterBar.innerHTML = '';

    // Date search bar
    const dateInput = document.createElement('input');
    dateInput.type = 'text';
    dateInput.placeholder = 'Search by date (YYYYMMDD)';
    dateInput.style = 'padding:6px 10px; border-radius:4px; border:1px solid #ccc; min-width:140px;';

    // Track ID search bar
    const trackInput = document.createElement('input');
    trackInput.type = 'text';
    trackInput.placeholder = 'Search by Track ID';
    trackInput.style = 'padding:6px 10px; border-radius:4px; border:1px solid #ccc; min-width:120px;';

    // Filter as user types
    dateInput.addEventListener('input', () => {
        onFilter(dateInput.value.trim(), trackInput.value.trim());
    });
    trackInput.addEventListener('input', () => {
        onFilter(dateInput.value.trim(), trackInput.value.trim());
    });

    filterBar.appendChild(dateInput);
    filterBar.appendChild(trackInput);
}


function filterImages(images, date, trackId) {
    return images.filter(img => {
        let match = true;
        if (date) {
            const imgDate = img.timestamp && img.timestamp !== 'Unknown' ? img.timestamp.split('-')[0] : '';
            match = match && (imgDate === date);
        }
        if (trackId) {
            match = match && (String(img.track_id) === String(trackId));
        }
        return match;
    });
}

// Expose for use in gallery.html
window.galleryFilters = { renderFilters, filterImages };
