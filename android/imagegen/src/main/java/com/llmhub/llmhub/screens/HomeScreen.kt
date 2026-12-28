package com.llmhub.llmhub.screens

import androidx.compose.animation.*
import androidx.compose.animation.core.*
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material.icons.outlined.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.draw.alpha
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.border
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.platform.LocalUriHandler
import com.llmhub.llmhub.R
import com.llmhub.llmhub.repository.GithubRepository
import androidx.compose.ui.platform.LocalContext
import com.llmhub.llmhub.data.ThemePreferences

/** Home card look, matching the iOS Home screen (HomeScreen.swift SmallFeatureCardView). */
private data class HomeCardStyle(
    val container: Color,
    val overlay: Brush,
    val stroke: Brush,
    val tile: Color,
    val tileStroke: Color,
    val accent: Color,
    val cta: Color,
    val onCta: Color,
    val title: Color,
    val body: Color,
    val decor: Color,
    val elevation: Dp,
)

/**
 * As on iOS: a frosted "glass" card, the feature's two-colour gradient over it (18%), a 1dp stroke fading from the top-left, and a white icon in a glass ring. Dark
 * theme uses iOS's values; light theme puts the same tinted glass on white with dark text.
 */
@Composable
private fun homeCardStyle(feature: FeatureCard): HomeCardStyle {
    val scheme = MaterialTheme.colorScheme
    val isDark = scheme.background.luminance() < 0.5f
    val tint = 0.18f
    val overlay = Brush.linearGradient(listOf(feature.gradient.first.copy(alpha = tint), feature.gradient.second.copy(alpha = tint)))
    return if (isDark) {
        HomeCardStyle(
            // iOS glassFill measured over its dark background.
            container = lerp(scheme.background, Color(0xFF867F72), 0.2f).let { lerp(it, Color.White, 0.06f) },
            overlay = overlay,
            stroke = Brush.linearGradient(listOf(Color.White.copy(alpha = 0.35f), Color.White.copy(alpha = 0.06f))),
            tile = Color.White.copy(alpha = 0.12f),
            tileStroke = Color.White.copy(alpha = 0.24f),
            accent = Color.White,
            cta = Color.White.copy(alpha = 0.75f),
            onCta = Color(0xFF233E88),
            title = Color.White,
            body = Color.White.copy(alpha = 0.9f),
            decor = Color.White.copy(alpha = 0.08f),
            elevation = 4.dp,
        )
    } else {
        HomeCardStyle(
            container = Color.White,
            overlay = overlay,
            stroke = Brush.linearGradient(listOf(Color.Black.copy(alpha = 0.10f), Color.Black.copy(alpha = 0.03f))),
            tile = Color.White.copy(alpha = 0.7f),
            tileStroke = Color.Black.copy(alpha = 0.06f),
            accent = Color(0xFF1B1E24),
            // As on iOS: a white pill with navy text, matching the white icon tiles on the tinted card.
            cta = Color.White.copy(alpha = 0.9f),
            onCta = Color(0xFF233E88),
            title = Color(0xFF1B1E24),
            body = Color(0xFF1B1E24).copy(alpha = 0.72f),
            decor = Color(0xFF233E88).copy(alpha = 0.08f),
            elevation = 2.dp,
        )
    }
}

data class FeatureCard(
    val title: Int,
    val description: Int,
    val icon: ImageVector,
    val gradient: Pair<Color, Color>,
    val darkColor: Color,
    val route: String
)


@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun HomeScreen(
    onNavigateToFeature: (String) -> Unit,
    onNavigateToSettings: () -> Unit,
    onNavigateToModels: () -> Unit
) {
    val uriHandler = LocalUriHandler.current
    val context = LocalContext.current
    val preferences = remember { ThemePreferences(context) }
    
    // Feature cards data
    val features = remember {
        listOf(
            FeatureCard(
                title = R.string.feature_image_generator,
                description = R.string.feature_image_generator_desc,
                icon = Icons.Filled.Palette,
                gradient = Pair(Color(0xFF9CC3FF), Color(0xFF5B86D2)),
                darkColor = Color(0xFF2A1854),
                route = "image_generator"
            ),
            FeatureCard(
                title = R.string.feature_image_upscale,
                description = R.string.feature_image_upscale_desc,
                icon = Icons.Filled.AutoFixHigh,
                gradient = Pair(Color(0xFF8FD3FF), Color(0xFF3F7DD8)),
                darkColor = Color(0xFF14403A),
                route = "image_upscale"
            )
        )
    }

    
    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Text(
                            text = stringResource(R.string.app_name),
                            style = MaterialTheme.typography.headlineSmall,
                            fontWeight = FontWeight.Bold
                        )
                    }
                },
                actions = {
                    // GitHub Stars
                    val stars by preferences.githubStars.collectAsState(initial = 0)
                    
                    // Sync stars once
                    LaunchedEffect(Unit) {
                        GithubRepository.refreshStars(preferences)
                    }

                    if (stars > 0) {
                        Surface(
                            shape = CircleShape,
                            color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f),
                            modifier = Modifier
                                .padding(end = 8.dp)
                                .clip(CircleShape)
                                .clickable { uriHandler.openUri("https://github.com/timmyy123/LLM-Hub") }
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                Icon(
                                    imageVector = rememberGithubIcon(),
                                    contentDescription = "GitHub Stars",
                                    modifier = Modifier.size(16.dp),
                                    tint = MaterialTheme.colorScheme.onSurface
                                )
                                Icon(
                                    imageVector = Icons.Filled.Star,
                                    contentDescription = null,
                                    modifier = Modifier.size(16.dp),
                                    tint = MaterialTheme.colorScheme.onSurface
                                )
                                Text(
                                    text = "$stars",
                                    style = MaterialTheme.typography.labelMedium,
                                    fontWeight = FontWeight.Bold,
                                    color = MaterialTheme.colorScheme.onSurface
                                )
                            }
                        }
                    }

                    // Models Button
                    IconButton(onClick = onNavigateToModels) {
                        Icon(
                            imageVector = Icons.Outlined.Download,
                            contentDescription = stringResource(R.string.download_models),
                            tint = MaterialTheme.colorScheme.onSurface
                        )
                    }

                    // Settings Button
                    IconButton(onClick = onNavigateToSettings) {
                        Icon(
                            imageVector = Icons.Outlined.Settings,
                            contentDescription = stringResource(R.string.settings),
                            tint = MaterialTheme.colorScheme.onSurface
                        )
                    }
                }
            )
        }
    ) { paddingValues ->
        BoxWithConstraints(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
        ) {
            val isLandscapeLayout = maxWidth > maxHeight
            val isTabletLayout = minOf(maxWidth, maxHeight) >= 600.dp
            val isPhoneLandscapeLayout = isLandscapeLayout && !isTabletLayout

            val isTabletPortrait = isTabletLayout && !isLandscapeLayout
            val isTabletLandscape = isTabletLayout && isLandscapeLayout

            val horizontalPadding = when {
                isPhoneLandscapeLayout -> 10.dp
                isTabletLayout -> 24.dp
                else -> 16.dp
            }
            val verticalPadding = when {
                isPhoneLandscapeLayout -> 8.dp
                isTabletLayout -> 20.dp
                else -> 16.dp
            }
            val sectionSpacing = when {
                isPhoneLandscapeLayout -> 8.dp
                else -> 14.dp
            }
            val rowSpacing = when {
                isPhoneLandscapeLayout -> 8.dp
                else -> 12.dp
            }

            val toolsColumns = if (isLandscapeLayout) 4 else 2

            val featureCardHeight = when {
                isPhoneLandscapeLayout -> 72.dp
                isTabletPortrait -> 118.dp
                isTabletLandscape -> 96.dp
                else -> 108.dp
            }

            val compactCards = isPhoneLandscapeLayout
            LazyColumn(
                modifier = Modifier.fillMaxSize(),
                contentPadding = PaddingValues(horizontal = horizontalPadding, vertical = verticalPadding),
                verticalArrangement = Arrangement.spacedBy(sectionSpacing)
            ) {
                item {
                    Column(verticalArrangement = Arrangement.spacedBy(rowSpacing)) {
                        features.chunked(toolsColumns).forEach { rowFeatures ->
                            Row(horizontalArrangement = Arrangement.spacedBy(rowSpacing), modifier = Modifier.fillMaxWidth()) {
                                rowFeatures.forEach { feature ->
                                    Box(modifier = Modifier.weight(1f)) {
                                        SmallFeatureCard(
                                            feature = feature,
                                            cardHeight = featureCardHeight,
                                            compact = compactCards,
                                            onClick = { onNavigateToFeature(feature.route) }
                                        )
                                    }
                                }
                                repeat((toolsColumns - rowFeatures.size).coerceAtLeast(0)) {
                                    Spacer(modifier = Modifier.weight(1f))
                                }
                            }
                        }
                    }
                }

                item { Spacer(modifier = Modifier.height(6.dp)) }
            }
        }
    }
}

@Composable
private fun SmallFeatureCard(
    feature: FeatureCard,
    cardHeight: Dp,
    compact: Boolean,
    onClick: () -> Unit
) {
    val isDark = MaterialTheme.colorScheme.surface.luminance() < 0.5f
    val style = homeCardStyle(feature)

    Card(
        modifier = Modifier
            .fillMaxWidth()
            .height(cardHeight)
            .clickable { onClick() },
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(containerColor = style.container),
        border = BorderStroke(1.dp, style.stroke),
        elevation = CardDefaults.cardElevation(defaultElevation = style.elevation)
    ) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(
                    style.overlay
                )
                .padding(if (compact) 8.dp else 12.dp)
        ) {
            Column(
                modifier = Modifier.fillMaxHeight(),
                verticalArrangement = if (compact) Arrangement.spacedBy(4.dp) else Arrangement.spacedBy(8.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(if (compact) 28.dp else 40.dp)
                        .clip(CircleShape)
                        .background(style.tile)
                        .border(1.dp, style.tileStroke, CircleShape),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = feature.icon,
                        contentDescription = null,
                        tint = style.accent,
                        modifier = Modifier.size(if (compact) 16.dp else 22.dp)
                    )
                }

                Text(
                    text = stringResource(feature.title),
                    style = if (compact) MaterialTheme.typography.titleSmall else MaterialTheme.typography.titleLarge,
                    color = style.title,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1
                )
            }

        }
    }
}

@Composable
fun rememberGithubIcon(): ImageVector {
    return remember {
        ImageVector.Builder(
            name = "Github",
            defaultWidth = 24.dp,
            defaultHeight = 24.dp,
            viewportWidth = 24f,
            viewportHeight = 24f
        ).apply {
            addPath(
                pathData = androidx.compose.ui.graphics.vector.PathParser()
                    .parsePathString(
                        "M12 2A10 10 0 0 0 2 12c0 4.42 2.87 8.17 6.84 9.5.5.08.66-.23.66-.5v-1.69c-2.77.6-3.36-1.34-3.36-1.34-.46-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.6.07-.6 1 .07 1.53 1.03 1.53 1.03.87 1.52 2.34 1.07 2.91.83.09-.65.35-1.09.63-1.34-2.22-.25-4.55-1.11-4.55-4.92 0-1.11.38-2 1.03-2.71-.1-.25-.45-1.29.1-2.64 0 0 .84-.27 2.75 1.02.79-.22 1.65-.33 2.5-.33.85 0 1.71.11 2.5.33 1.91-1.29 2.75-1.02 2.75-1.02.55 1.35.2 2.39.1 2.64.65.71 1.03 1.6 1.03 2.71 0 3.82-2.34 4.66-4.57 4.91.36.31.69.92.69 1.85V21c0 .27.16.59.67.5C19.14 20.16 22 16.42 22 12A10 10 0 0 0 12 2Z"
                    )
                    .toNodes(),
                fill = androidx.compose.ui.graphics.SolidColor(androidx.compose.ui.graphics.Color.Black)
            )
        }.build()
    }
}
