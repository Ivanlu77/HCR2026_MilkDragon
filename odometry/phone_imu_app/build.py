"""Build PhoneImu.apk with bare SDK tools (javac -> d8 -> aapt2 -> zipalign -> apksigner), no Gradle.

Usage: python build.py [--install]
"""
import os, shutil, subprocess, sys, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV = Path(os.environ.get("ANDROID_DEV", r"C:\Users\35094\android-dev"))
JDK, SDK = DEV / "jdk", DEV / "sdk"
BT = SDK / "build-tools" / "35.0.0"
ANDROID_JAR = SDK / "platforms" / "android-35" / "android.jar"
OUT = HERE / "build"
KEYSTORE = HERE / "debug.keystore"
APK = HERE / "PhoneImu.apk"

env = dict(os.environ, JAVA_HOME=str(JDK), PATH=f"{JDK / 'bin'}{os.pathsep}{os.environ['PATH']}")


def run(*cmd):
    print(">", " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, env=env)


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    classes = OUT / "classes"
    classes.mkdir(parents=True)

    sources = sorted((HERE / "src").rglob("*.java"))
    run(JDK / "bin" / "javac", "-source", "11", "-target", "11", "-Xlint:-options", "-encoding", "UTF-8",
        "-classpath", ANDROID_JAR, "-d", classes, *sources)
    run(BT / "d8.bat", "--release", "--min-api", "24", "--lib", ANDROID_JAR, "--output", OUT,
        *sorted(classes.rglob("*.class")))

    unsigned = OUT / "unsigned.apk"
    run(BT / "aapt2.exe", "link", "-o", unsigned, "--manifest", HERE / "AndroidManifest.xml", "-I", ANDROID_JAR,
        "--min-sdk-version", "24", "--target-sdk-version", "35", "--version-code", "1", "--version-name", "1.0")
    with zipfile.ZipFile(unsigned, "a") as z:
        z.write(OUT / "classes.dex", "classes.dex")

    aligned = OUT / "aligned.apk"
    run(BT / "zipalign.exe", "-f", "-p", "4", unsigned, aligned)

    if not KEYSTORE.exists():
        run(JDK / "bin" / "keytool", "-genkeypair", "-keystore", KEYSTORE, "-storepass", "android",
            "-keypass", "android", "-alias", "debug", "-keyalg", "RSA", "-keysize", "2048",
            "-validity", "10000", "-dname", "CN=PhoneImu Debug")
    run(BT / "apksigner.bat", "sign", "--ks", KEYSTORE, "--ks-pass", "pass:android", "--key-pass", "pass:android",
        "--out", APK, aligned)
    run(BT / "apksigner.bat", "verify", APK)
    print(f"\nBuilt {APK} ({APK.stat().st_size // 1024} KB)")

    if "--install" in sys.argv:
        run(SDK / "platform-tools" / "adb.exe", "install", "-r", APK)


if __name__ == "__main__":
    main()
