"""
Convenience launcher for Stock Market Trend Analyst.
Checks packages, prepares the dataset, and starts Flask.
"""
import sys
import subprocess

def check_and_install_dependencies():
    required = ["flask", "pandas", "numpy", "scikit-learn", "joblib"]
    missing = []
    for pkg in required:
        try:
            __import__(pkg.replace("-", "_"))
        except ImportError:
            missing.append(pkg)
            
    if missing:
        print(f"Installing missing packages: {', '.join(missing)}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Dependencies installed successfully!\n")

if __name__ == "__main__":
    check_and_install_dependencies()
    from app import app
    print("\n=======================================================")
    print("🚀 Stock Market Trend Analyst is starting...")
    print("🔗 Access the Dashboard at: http://127.0.0.1:5000")
    print("=======================================================\n")
    app.run(host="0.0.0.0", port=5000, debug=True)
