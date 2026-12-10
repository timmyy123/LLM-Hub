package com.llmhub.llmhub.screens

import android.app.Activity
import androidx.annotation.StringRes
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.VolumeUp
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.llmhub.llmhub.LlmHubApplication
import com.llmhub.llmhub.R
import kotlinx.coroutines.launch

/** One row of the Premium list: a feature's Home icon and colours, its name and an optional line under it. */
private data class PremiumFeature(
    val icon: ImageVector,
    val gradient: Pair<Color, Color>,
    @StringRes val title: Int,
    @StringRes val description: Int? = null,
)

// The Home cards' icons and gradients (HomeScreen.kt), so a feature looks the same here as on Home. Rows that are
// not a Home card use the AI Chat colours.
private val brandGradient = Pair(Color(0xFF7EA3FF), Color(0xFF5E79DA))

private val premiumFeatures = listOf(
    PremiumFeature(Icons.Filled.Code, Pair(Color(0xFFA8BCFF), Color(0xFF5F76BE)), R.string.feature_vibe_coder, R.string.feature_vibe_coder_desc),
    PremiumFeature(Icons.Filled.Palette, Pair(Color(0xFF9CC3FF), Color(0xFF5B86D2)), R.string.feature_image_generator, R.string.feature_image_generator_desc),
    PremiumFeature(Icons.Filled.Healing, Pair(Color(0xFFFFC7A8), Color(0xFFE0786A)), R.string.feature_image_inpainting, R.string.feature_image_inpainting_desc),
    PremiumFeature(Icons.Filled.ContentCut, Pair(Color(0xFFB9E8A8), Color(0xFF4FA06A)), R.string.feature_bg_removal, R.string.feature_bg_removal_desc),
    PremiumFeature(Icons.Filled.Movie, Pair(Color(0xFFFF99C8), Color(0xFFFC4B93)), R.string.feature_video_generator, R.string.feature_video_generator_desc),
    PremiumFeature(Icons.Filled.MusicNote, Pair(Color(0xFFFF9A9E), Color(0xFFFECFEF)), R.string.feature_music_generator, R.string.feature_music_generator_desc),
    PremiumFeature(Icons.Filled.AutoAwesome, Pair(Color(0xFFC4B5FD), Color(0xFF8B6FD6)), R.string.feature_creator_generation, R.string.feature_creator_generation_desc),
    PremiumFeature(Icons.Filled.GraphicEq, Pair(Color(0xFF89D3F7), Color(0xFF3A68CC)), R.string.feature_vibevoice, R.string.feature_vibevoice_desc),
    PremiumFeature(Icons.Filled.PhotoCamera, Pair(Color(0xFF9BE7C4), Color(0xFF2F8F83)), R.string.feature_live_camera, R.string.feature_live_camera_desc),
    PremiumFeature(Icons.Filled.SmartToy, Pair(Color(0xFFA78BFA), Color(0xFFEC4899)), R.string.feature_agent, R.string.feature_agent_desc),
    PremiumFeature(Icons.AutoMirrored.Filled.VolumeUp, Pair(Color(0xFF9EE6F0), Color(0xFF4A96D4)), R.string.premium_feature_tts),
    PremiumFeature(Icons.Filled.FileUpload, brandGradient, R.string.premium_feature_import_models),
    PremiumFeature(Icons.Filled.Search, brandGradient, R.string.premium_feature_web_search),
    PremiumFeature(Icons.Filled.Psychology, brandGradient, R.string.premium_feature_memory),
    PremiumFeature(Icons.Filled.Update, brandGradient, R.string.premium_feature_future),
)

/** The Premium purchase screen, in the app's Material 3 theme (light and dark). */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PremiumScreen(
    onNavigateBack: () -> Unit
) {
    val context = LocalContext.current
    val activity = context as? Activity
    val billingManager = (context.applicationContext as LlmHubApplication).billingManager
    val coroutineScope = rememberCoroutineScope()
    // Phones with no image model to download never see the Image Generator.
    val imageGeneratorOffered by produceState(initialValue = false) {
        value = com.llmhub.llmhub.imagegen.StableDiffusionHelper.isOffered()
    }

    val isPremium by billingManager.isPremium.collectAsState()
    val productPrice by billingManager.productPrice.collectAsState()

    var isRestoring by remember { mutableStateOf(false) }
    var restoreMessage by remember { mutableStateOf<String?>(null) }
    val snackbarHostState = remember { SnackbarHostState() }

    // Restore from the server when the screen opens: catches a purchase made on another device.
    LaunchedEffect(Unit) {
        if (!isPremium) {
            isRestoring = true
            billingManager.restorePurchasesFromServer()
            isRestoring = false
        }
    }

    LaunchedEffect(restoreMessage) {
        restoreMessage?.let {
            snackbarHostState.showSnackbar(it)
            restoreMessage = null
        }
    }

    Scaffold(
        snackbarHost = { SnackbarHost(snackbarHostState) },
        topBar = {
            TopAppBar(
                title = {},
                navigationIcon = {
                    if (isPremium) {
                        // Premium benefits is a settings sub-screen: same back arrow as the others.
                        IconButton(onClick = onNavigateBack, modifier = Modifier.size(48.dp)) {
                            Icon(
                                Icons.Default.ArrowBack,
                                contentDescription = stringResource(R.string.content_description_back),
                                tint = MaterialTheme.colorScheme.onSurface
                            )
                        }
                    } else {
                        IconButton(onClick = onNavigateBack) {
                            Icon(Icons.Filled.Close, contentDescription = stringResource(R.string.close))
                        }
                    }
                }
            )
        },
        bottomBar = {
            if (!isPremium) {
                Surface(tonalElevation = 3.dp) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .navigationBarsPadding()
                            .padding(horizontal = 20.dp, vertical = 12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Button(
                            onClick = { activity?.let { billingManager.launchPurchaseFlow(it) } },
                            modifier = Modifier
                                .fillMaxWidth()
                                .heightIn(min = 52.dp)
                        ) {
                            if (productPrice != null) {
                                Text(stringResource(R.string.premium_button_unlock), fontWeight = FontWeight.SemiBold)
                                Spacer(Modifier.width(8.dp))
                                Text(productPrice!!, fontWeight = FontWeight.SemiBold)
                            } else {
                                Text(stringResource(R.string.premium_price_loading))
                            }
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            TextButton(
                                onClick = {
                                    isRestoring = true
                                    coroutineScope.launch {
                                        billingManager.restorePurchasesFromServer()
                                        isRestoring = false
                                        restoreMessage = if (billingManager.isPremium.value)
                                            context.getString(R.string.premium_restore_success)
                                        else
                                            context.getString(R.string.premium_restore_nothing)
                                    }
                                },
                                enabled = !isRestoring
                            ) {
                                if (isRestoring) {
                                    CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                                    Spacer(Modifier.width(8.dp))
                                }
                                Text(stringResource(R.string.premium_button_restore))
                            }
                            TextButton(onClick = onNavigateBack) {
                                Text(stringResource(R.string.premium_button_later))
                            }
                        }
                        Text(
                            text = stringResource(R.string.premium_payment_note),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            textAlign = TextAlign.Center
                        )
                    }
                }
            }
        }
    ) { paddingValues ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            // Premium users see only the list of what Premium includes: no crown.
            if (!isPremium) {
                Box(
                    modifier = Modifier
                        .size(72.dp)
                        .clip(RoundedCornerShape(20.dp))
                        .background(Brush.linearGradient(listOf(brandGradient.first, brandGradient.second))),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Filled.WorkspacePremium,
                        contentDescription = null,
                        tint = Color.White,
                        modifier = Modifier.size(40.dp)
                    )
                }

                Spacer(Modifier.height(16.dp))
            }

            Text(
                text = stringResource(if (isPremium) R.string.premium_active_title else R.string.premium_title),
                style = MaterialTheme.typography.headlineSmall,
                fontWeight = FontWeight.SemiBold,
                color = MaterialTheme.colorScheme.onBackground,
                textAlign = TextAlign.Center
            )
            Spacer(Modifier.height(6.dp))
            Text(
                text = stringResource(if (isPremium) R.string.premium_active_subtitle else R.string.premium_subtitle),
                style = MaterialTheme.typography.bodyLarge,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                textAlign = TextAlign.Center
            )

            Spacer(Modifier.height(24.dp))

            // Premium users see the same list as what their Premium unlocks.
            Card(
                modifier = Modifier.fillMaxWidth(),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainer)
            ) {
                Column(modifier = Modifier.padding(vertical = 8.dp)) {
                    premiumFeatures
                        .filter { it.title != R.string.feature_image_generator || imageGeneratorOffered }
                        .forEach { PremiumFeatureRow(it) }
                }
            }

            Spacer(Modifier.height(24.dp))
        }
    }
}

@Composable
private fun PremiumFeatureRow(feature: PremiumFeature) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            modifier = Modifier
                .size(36.dp)
                .clip(RoundedCornerShape(10.dp))
                .background(Brush.linearGradient(listOf(feature.gradient.first, feature.gradient.second))),
            contentAlignment = Alignment.Center
        ) {
            Icon(
                imageVector = feature.icon,
                contentDescription = null,
                tint = Color.White,
                modifier = Modifier.size(20.dp)
            )
        }
        Spacer(Modifier.width(16.dp))
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = stringResource(feature.title),
                style = MaterialTheme.typography.bodyLarge,
                color = MaterialTheme.colorScheme.onSurface
            )
            feature.description?.let {
                Text(
                    text = stringResource(it),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }
    }
}
