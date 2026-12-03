// Wraps boltffi's `pack android` output (../ffi/dist/android) into an AAR.
// Run `boltffi pack android` in ../ffi first, then `./gradlew assembleRelease`.
plugins {
    id("com.android.library") version "9.5.3" // AGP 9 compiles Kotlin itself; no kotlin-android plugin
}

android {
    namespace = "com.objectrecognizer"
    compileSdk = 35
    ndkVersion = "30.0.16138531" // lets AGP strip the .so (boltffi leaves symbols in)
    defaultConfig { minSdk = 24 }
    sourceSets["main"].apply {
        kotlin.directories += "../ffi/dist/android/kotlin"
        jniLibs.directories += "../ffi/dist/android/jniLibs"
    }
}

dependencies {
    // The FFI uses ort load-dynamic: libonnxruntime.so must come from here, >= 1.31.
    api("com.microsoft.onnxruntime:onnxruntime-android:1.31.0")
}
