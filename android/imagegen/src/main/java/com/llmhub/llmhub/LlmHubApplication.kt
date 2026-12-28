package com.llmhub.llmhub

import android.app.Application
import android.content.Context
import com.llmhub.llmhub.data.DeviceInfo
import com.llmhub.llmhub.data.ThemePreferences
import com.llmhub.llmhub.utils.LocaleHelper
import com.llmhub.llmhub.utils.CrashNotice
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking

class LlmHubApplication : Application() {
    override fun onCreate() {
        super.onCreate()
        DeviceInfo.init(this)
        // The :litert_sd process only runs one model (LiteRtSdService).
        if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.P && getProcessName().endsWith(":litert_sd")) return
        CrashNotice.installJavaCrashHandler(this)
        // Apply saved language preference or system locale
        applySavedLanguage()
    }
    
    override fun attachBaseContext(base: Context) {
        // Try to apply saved language preference first
        val context = try {
            val themePreferences = ThemePreferences(base)
            val savedLanguage = runBlocking { themePreferences.appLanguage.first() }
            LocaleHelper.setLocale(base, savedLanguage)
        } catch (e: Exception) {
            // Fallback to system locale if unable to read preferences
            LocaleHelper.setLocale(base)
        }
        super.attachBaseContext(context)
    }
    
    private fun applySavedLanguage() {
        try {
            val themePreferences = ThemePreferences(this)
            runBlocking {
                val savedLanguage = themePreferences.appLanguage.first()
                LocaleHelper.applyLocale(this@LlmHubApplication, savedLanguage)
            }
        } catch (e: Exception) {
            // Fallback to system locale if error occurs
            LocaleHelper.setLocale(this)
        }
    }
}
