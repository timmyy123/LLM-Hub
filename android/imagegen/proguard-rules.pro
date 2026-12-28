-keepattributes SourceFile,LineNumberTable,*Annotation*,Signature,InnerClasses,EnclosingMethod
-renamesourcefileattribute SourceFile

-keepclasseswithmembernames class * {
    native <methods>;
}

# Stable Diffusion backends and the JNI entry points of :sdcpp
-keep class com.llmhub.llmhub.service.SDBackendService { *; }
-keep class com.llmhub.llmhub.imagegen.** { *; }
-keep class com.llmhub.llmhub.videogen.SdCppNative { *; }

# LiteRT (JNI)
-keep class com.google.ai.edge.litert.** { *; }
-dontwarn com.google.ai.edge.**

# LLMModel lists are saved with Gson
-keepclassmembers class com.llmhub.llmhub.data.** {
    <fields>;
}
-keep class com.llmhub.llmhub.data.LLMModel { *; }
-keep class com.llmhub.llmhub.data.ModelRequirements { *; }
-keep class com.google.gson.** { *; }
-dontwarn com.google.gson.**

-dontwarn okhttp3.**
-dontwarn okio.**
-dontwarn io.ktor.**
-dontwarn org.slf4j.**
