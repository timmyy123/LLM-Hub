package com.llmhub.llmhub.screens

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.text.TextAutoSize
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Download
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.layout
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.ThemePreferences
import com.llmhub.llmhub.repository.GithubRepository

private enum class ImageTool(val title: Int) {
    GENERATE(R.string.feature_image_generator),
    UPSCALE(R.string.feature_image_upscale),
}

/**
 * The app's main screen: Image Generator and Image Upscale behind two tabs. Both stay composed, so prompts and pictures
 * survive a tab change; the tab being left stops its work and unloads its model, because both use one backend process.
 *
 * [visible] is false while Settings, Models or another screen covers this one. The loaded model and running work stay.
 */
@Composable
fun ImageToolsScreen(
    visible: Boolean,
    onNavigateToModels: () -> Unit,
    onNavigateToModelsCategory: (DownloadCategory) -> Unit,
    onNavigateToSettings: () -> Unit
) {
    var tool by rememberSaveable { mutableStateOf(ImageTool.GENERATE) }
    val focusManager = LocalFocusManager.current
    val context = LocalContext.current
    val preferences = remember { ThemePreferences(context) }
    val stars by preferences.githubStars.collectAsState(initial = 0)
    LaunchedEffect(Unit) {
        GithubRepository.refreshStars(preferences)
    }

    val topBar: @Composable (@Composable RowScope.() -> Unit) -> Unit = { toolActions ->
        ImageToolsTopBar(
            tool = tool,
            stars = stars,
            onToolSelected = {
                focusManager.clearFocus()
                tool = it
            },
            onNavigateToModels = {
                focusManager.clearFocus()
                onNavigateToModels()
            },
            onNavigateToSettings = {
                focusManager.clearFocus()
                onNavigateToSettings()
            },
            toolActions = toolActions
        )
    }

    Box(modifier = Modifier.fillMaxSize()) {
        Box(modifier = Modifier.shownIf(tool == ImageTool.GENERATE)) {
            ImageGeneratorScreen(
                selected = tool == ImageTool.GENERATE,
                visible = visible,
                topBar = topBar,
                onNavigateToModels = { onNavigateToModelsCategory(DownloadCategory.IMAGE_GENERATION) }
            )
        }
        Box(modifier = Modifier.shownIf(tool == ImageTool.UPSCALE)) {
            ImageUpscaleScreen(
                selected = tool == ImageTool.UPSCALE,
                visible = visible,
                topBar = topBar,
                onNavigateToModels = { onNavigateToModelsCategory(DownloadCategory.IMAGE_UPSCALE) }
            )
        }
    }
}

/** Keeps the content composed but not placed when [shown] is false: not drawn, not touchable, not read out. */
private fun Modifier.shownIf(shown: Boolean): Modifier = layout { measurable, constraints ->
    val placeable = measurable.measure(constraints)
    layout(placeable.width, placeable.height) { if (shown) placeable.place(0, 0) }
}

/** App name, GitHub stars, the tool's own buttons, Models and Settings, with the tabs below; on wide windows the tabs replace the name. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ImageToolsTopBar(
    tool: ImageTool,
    stars: Int,
    onToolSelected: (ImageTool) -> Unit,
    onNavigateToModels: () -> Unit,
    onNavigateToSettings: () -> Unit,
    toolActions: @Composable RowScope.() -> Unit
) {
    BoxWithConstraints {
        val wide = maxWidth >= 600.dp
        Column {
            TopAppBar(
                title = {
                    if (wide) {
                        ImageToolTabs(tool, onToolSelected, Modifier.widthIn(max = 480.dp))
                    } else {
                        Text(
                            text = stringResource(R.string.app_name),
                            // The bar measures the title 4 dp too wide; the rest is the gap to the stars.
                            modifier = Modifier.padding(end = 12.dp),
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            // Narrow phones: the whole name in a smaller size instead of a cut one.
                            autoSize = TextAutoSize.StepBased(minFontSize = 8.sp, maxFontSize = 22.sp, stepSize = 0.5.sp)
                        )
                    }
                },
                actions = {
                    GithubStars(stars)
                    toolActions()
                    IconButton(onClick = onNavigateToModels) {
                        Icon(Icons.Outlined.Download, contentDescription = stringResource(R.string.download_models))
                    }
                    IconButton(onClick = onNavigateToSettings) {
                        Icon(Icons.Outlined.Settings, contentDescription = stringResource(R.string.settings))
                    }
                }
            )
            if (!wide) {
                ImageToolTabs(tool, onToolSelected)
                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ImageToolTabs(tool: ImageTool, onToolSelected: (ImageTool) -> Unit, modifier: Modifier = Modifier) {
    PrimaryTabRow(
        selectedTabIndex = tool.ordinal,
        modifier = modifier,
        containerColor = Color.Transparent,
        divider = {}
    ) {
        ImageTool.entries.forEach { entry ->
            Tab(
                selected = tool == entry,
                onClick = { if (tool != entry) onToolSelected(entry) },
                unselectedContentColor = MaterialTheme.colorScheme.onSurfaceVariant,
                text = {
                    Text(
                        text = stringResource(entry.title),
                        fontWeight = if (tool == entry) FontWeight.Bold else FontWeight.Normal,
                        textAlign = TextAlign.Center,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            )
        }
    }
}
