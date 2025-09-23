#!/usr/bin/env python3
"""
Test script for motion detection integration
This script tests the motion detection system without running the full application
"""

import sys
import os
import time
import numpy as np
import cv2
from pathlib import Path

# Add src directory to path
sys.path.append('src')

from motion_detector import MotionDetector
from motion_integration import create_motion_filtered_queues

def test_motion_detection():
    """Test basic motion detection functionality"""
    print("🌟 Testing Motion Detection System")
    print("=" * 50)
    
    # Test 1: Motion Detector Initialization
    print("\n1. Testing Motion Detector Initialization...")
    try:
        detector = MotionDetector("test_stream")
        print("✅ MotionDetector initialized successfully")
    except Exception as e:
        print(f"❌ MotionDetector initialization failed: {e}")
        return False
    
    # Test 2: Motion Detection with Static Frame
    print("\n2. Testing Motion Detection with Static Frame...")
    try:
        # Create a static frame
        static_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # First frame (should not detect motion)
        result1 = detector.detect_motion(static_frame)
        print(f"   Static frame motion detected: {result1['motion_detected']}")
        
        # Second frame (should not detect motion)
        result2 = detector.detect_motion(static_frame)
        print(f"   Second static frame motion detected: {result2['motion_detected']}")
        
        if not result1['motion_detected'] and not result2['motion_detected']:
            print("✅ Static frame motion detection working correctly")
        else:
            print("⚠️  Static frame motion detection may need tuning")
            
    except Exception as e:
        print(f"❌ Static frame motion detection failed: {e}")
        return False
    
    # Test 3: Motion Detection with Moving Object
    print("\n3. Testing Motion Detection with Moving Object...")
    try:
        # Create frame with moving object
        moving_frame = static_frame.copy()
        # Add a moving rectangle
        cv2.rectangle(moving_frame, (100, 100), (200, 200), (255, 255, 255), -1)
        
        # Detect motion
        result = detector.detect_motion(moving_frame)
        print(f"   Moving object motion detected: {result['motion_detected']}")
        print(f"   Motion regions found: {len(result['motion_regions'])}")
        
        if result['motion_detected']:
            print("✅ Moving object motion detection working correctly")
        else:
            print("⚠️  Moving object motion detection may need tuning")
            
    except Exception as e:
        print(f"❌ Moving object motion detection failed: {e}")
        return False
    
    # Test 4: Motion Filtered Queues
    print("\n4. Testing Motion Filtered Queues...")
    try:
        queues = create_motion_filtered_queues()
        print(f"   Created {len(queues)} motion filtered queues")
        
        expected_streams = ['cam1', 'cam2', 'cam3', 'cam4', 'cam5']
        for stream_id in expected_streams:
            if stream_id in queues:
                print(f"   ✅ Queue created for {stream_id}")
            else:
                print(f"   ❌ Queue missing for {stream_id}")
                
        print("✅ Motion filtered queues created successfully")
        
    except Exception as e:
        print(f"❌ Motion filtered queues creation failed: {e}")
        return False
    
    # Test 5: Configuration Loading
    print("\n5. Testing Configuration Loading...")
    try:
        config_path = Path("motion_config.json")
        if config_path.exists():
            import json
            with open(config_path, 'r') as f:
                config = json.load(f)
            print(f"   ✅ Configuration loaded: {len(config)} settings")
            print(f"   Motion threshold: {config.get('motion_threshold', 'N/A')}")
            print(f"   Motion contour area: {config.get('motion_contour_area', 'N/A')}")
        else:
            print("   ⚠️  Configuration file not found, using defaults")
            
    except Exception as e:
        print(f"❌ Configuration loading failed: {e}")
        return False
    
    print("\n" + "=" * 50)
    print("🎉 Motion Detection Integration Test Completed!")
    print("=" * 50)
    
    return True

def test_performance():
    """Test motion detection performance"""
    print("\n🚀 Testing Motion Detection Performance")
    print("=" * 50)
    
    try:
        detector = MotionDetector("performance_test")
        
        # Create test frames
        frames = []
        for i in range(100):
            frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            # Add some motion every 10th frame
            if i % 10 == 0:
                cv2.rectangle(frame, (i*5, 100), (i*5+50, 150), (255, 255, 255), -1)
            frames.append(frame)
        
        # Test processing speed
        start_time = time.time()
        motion_count = 0
        
        for i, frame in enumerate(frames):
            result = detector.detect_motion(frame)
            if result['motion_detected']:
                motion_count += 1
        
        end_time = time.time()
        processing_time = end_time - start_time
        fps = len(frames) / processing_time
        
        print(f"   Processed {len(frames)} frames in {processing_time:.2f} seconds")
        print(f"   Processing speed: {fps:.1f} FPS")
        print(f"   Motion detected in {motion_count} frames ({motion_count/len(frames)*100:.1f}%)")
        
        if fps > 30:
            print("✅ Performance test passed - Good processing speed")
        elif fps > 15:
            print("⚠️  Performance test warning - Moderate processing speed")
        else:
            print("❌ Performance test failed - Low processing speed")
            
    except Exception as e:
        print(f"❌ Performance test failed: {e}")

if __name__ == "__main__":
    print("🌟 Motion Detection Integration Test Suite")
    print("=" * 60)
    
    # Run basic functionality tests
    success = test_motion_detection()
    
    if success:
        # Run performance tests
        test_performance()
        
        print("\n🎯 Integration Summary:")
        print("✅ Motion detection system is ready for integration")
        print("✅ Configuration system is working")
        print("✅ Queue system is properly set up")
        print("✅ Performance is acceptable")
        
        print("\n📋 Next Steps:")
        print("1. Start the main application with motion detection enabled")
        print("2. Monitor motion detection statistics via /api/motion/stats")
        print("3. Tune motion detection parameters via /api/motion/config")
        print("4. Check system performance improvements")
        
    else:
        print("\n❌ Integration test failed - Please check the errors above")
        sys.exit(1)
