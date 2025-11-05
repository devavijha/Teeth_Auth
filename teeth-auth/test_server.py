#!/usr/bin/env python3
"""
Test script for Teeth Authentication Server
"""

import requests
import json

def test_health():
    """Test server health endpoint"""
    print("Testing /health endpoint...")
    try:
        response = requests.get("http://localhost:8000/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("✓ Server is healthy")
            print(f"  Model loaded: {data['model_loaded']}")
            print(f"  Templates loaded: {data['templates_loaded']}")
            print(f"  Number of templates: {data['num_templates']}")
            print(f"  EER threshold: {data['threshold']:.4f}")
            print(f"  Device: {data['device']}")
            return True
        else:
            print(f"✗ Server returned status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Error connecting to server: {e}")
        return False

def test_root():
    """Test root endpoint"""
    print("\nTesting root endpoint...")
    try:
        response = requests.get("http://localhost:8000/", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("✓ Root endpoint accessible")
            print(f"  Service: {data.get('service', 'Unknown')}")
            print(f"  Version: {data.get('version', 'Unknown')}")
            print(f"  Status: {data.get('status', 'Unknown')}")
            return True
        else:
            print(f"✗ Server returned status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

if __name__ == "__main__":
    print("🦷 Teeth Authentication Server Test")
    print("=" * 50)
    
    health_ok = test_health()
    root_ok = test_root()
    
    print("\n" + "=" * 50)
    if health_ok and root_ok:
        print("✓ All tests passed! Server is ready.")
        print("\nNext steps:")
        print("1. Launch mobile app: cd app && npx expo start")
        print("2. Scan QR code with Expo Go")
        print("3. Test teeth capture and verification")
    else:
        print("✗ Some tests failed. Check server logs.")
        print("\nTo start server:")
        print("  ./start_server.sh")
