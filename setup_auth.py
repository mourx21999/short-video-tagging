#!/usr/bin/env python3
"""
Setup script for HuggingFace authentication and environment configuration.
Run this script first before using the video tagging models.
"""

import os
import sys
from pathlib import Path
from huggingface_hub import login, whoami

def check_huggingface_auth():
    """Check if HuggingFace authentication is working"""
    try:
        user_info = whoami()
        print(f"✅ Already authenticated as: {user_info['name']}")
        return True
    except Exception:
        print("❌ Not authenticated with HuggingFace")
        return False

def setup_token_from_input():
    """Manually setup HuggingFace token"""
    print("\n🔐 HuggingFace Authentication Setup")
    print("=" * 50)
    print("1. Go to: https://huggingface.co/settings/tokens")
    print("2. Click 'New token'")
    print("3. Choose 'Read' access (sufficient for downloading models)")
    print("4. Copy the token and paste it below")
    print()
    
    token = input("Enter your HuggingFace token: ").strip()
    
    if not token:
        print("❌ No token provided")
        return False
    
    try:
        login(token=token)
        print("✅ Authentication successful!")
        
        # Ask if user wants to save to environment
        save = input("\nSave token to .env file? (y/n): ").lower().strip()
        if save == 'y':
            save_token_to_env(token)
        
        return True
    except Exception as e:
        print(f"❌ Authentication failed: {e}")
        return False

def save_token_to_env(token):
    """Save token to .env file"""
    env_file = Path(".env")
    
    # Read existing .env file if it exists
    env_content = ""
    if env_file.exists():
        with open(env_file, 'r') as f:
            lines = f.readlines()
        
        # Remove existing HUGGINGFACE_HUB_TOKEN line
        env_content = "".join([line for line in lines if not line.startswith("HUGGINGFACE_HUB_TOKEN=")])
    
    # Add new token
    env_content += f"HUGGINGFACE_HUB_TOKEN={token}\n"
    
    # Write back to .env file
    with open(env_file, 'w') as f:
        f.write(env_content)
    
    print(f"✅ Token saved to {env_file}")
    print("💡 Add this to your shell profile to load automatically:")
    print(f"   export $(cat {env_file.absolute()} | xargs)")

def check_dependencies():
    """Check if required dependencies are installed"""
    print("\n📦 Checking Dependencies")
    print("=" * 30)
    
    # Package names: (import_name, display_name)
    required_packages = [
        ("torch", "torch"),
        ("transformers", "transformers"), 
        ("huggingface_hub", "huggingface_hub"),
        ("librosa", "librosa"),
        ("PIL", "Pillow"),
        ("numpy", "numpy")
    ]
    
    missing_packages = []
    
    for import_name, display_name in required_packages:
        try:
            __import__(import_name)
            print(f"✅ {display_name}")
        except ImportError:
            print(f"❌ {display_name} - MISSING")
            missing_packages.append(display_name)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("📥 Install with: pip install -r model_requirements.txt")
        return False
    else:
        print("\n🎉 All dependencies are installed!")
        return True

def main():
    """Main setup function"""
    print("🚀 Video Tagging Models Setup")
    print("=" * 40)
    
    # Check dependencies first
    deps_ok = check_dependencies()
    if not deps_ok:
        print("\n❌ Please install missing dependencies before continuing")
        sys.exit(1)
    
    # Check authentication
    if check_huggingface_auth():
        print("🎉 Setup complete! You're ready to use the video tagging models.")
        return
    
    # Setup authentication
    print("\n🔐 Setting up HuggingFace authentication...")
    
    # Try interactive login first
    try:
        print("Attempting interactive login...")
        login()
        print("✅ Interactive login successful!")
    except Exception:
        print("❌ Interactive login failed, using manual token input...")
        success = setup_token_from_input()
        if not success:
            print("\n❌ Authentication setup failed")
            print("💡 You can still use some models without authentication")
            sys.exit(1)
    
    print("\n🎉 Setup complete! You're ready to use the video tagging models.")
    print("\n📝 Next steps:")
    print("1. Run: python model_loading_examples.py")
    print("2. Or run: python benchmark_models.py")

if __name__ == "__main__":
    main()