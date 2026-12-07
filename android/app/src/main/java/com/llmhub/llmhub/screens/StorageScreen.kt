package com.llmhub.llmhub.screens

import android.content.Context
import android.text.format.DateUtils
import android.text.format.Formatter
import androidx.annotation.StringRes
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.KeyboardArrowUp
import androidx.compose.material.icons.filled.Movie
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.MusicNote
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import coil.compose.AsyncImage
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.GeneratedMedia
import com.llmhub.llmhub.data.InpaintModels
import com.llmhub.llmhub.data.StorageGroup
import com.llmhub.llmhub.data.StorageItem
import com.llmhub.llmhub.data.StorageKind
import com.llmhub.llmhub.imagegen.imageExtraLabel
import com.llmhub.llmhub.viewmodels.ModelDownloadViewModel
import com.llmhub.llmhub.viewmodels.StorageViewModel
import kotlinx.coroutines.launch

/** A delete waiting for the user's OK: one item, or every deletable item of a group. */
private data class PendingDelete(val items: List<StorageItem>, val group: StorageGroup?)

/** What the generated music, video and image rows need from the screen. */
private class MediaActions(
    val files: Map<GeneratedMedia.Type, List<GeneratedMedia.MediaFile>>,
    val expanded: Map<GeneratedMedia.Type, Boolean>,
    val onToggle: (GeneratedMedia.Type) -> Unit,
    val onOpen: (GeneratedMedia.MediaFile) -> Unit,
    val onShare: (GeneratedMedia.MediaFile) -> Unit,
    val onSave: (GeneratedMedia.MediaFile) -> Unit,
    val onDelete: (GeneratedMedia.MediaFile) -> Unit
)

/**
 * Settings > Storage: everything LLM Hub stores (models, unfinished downloads, leftovers, imports, files the features
 * made, caches, chats and settings), by group and size, with a delete for each item and group. Generated music, videos
 * and images open into a list of their files, each of which plays or shows in the app and can be shared, saved to the
 * device or deleted.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun StorageScreen(
    onNavigateBack: () -> Unit,
    storageViewModel: StorageViewModel = viewModel(),
    downloadViewModelOverride: ModelDownloadViewModel? = null
) {
    val context = LocalContext.current
    // The same activity-wide AI Models view model as ModelDownloadScreen, so a delete here shows there at once (a
    // screen-scoped copy left AI Models listing a deleted model as downloaded).
    val activity = context as androidx.activity.ComponentActivity
    val downloadViewModel = downloadViewModelOverride ?: androidx.lifecycle.ViewModelProvider(
        activity,
        androidx.lifecycle.ViewModelProvider.AndroidViewModelFactory.getInstance(activity.application)
    )[ModelDownloadViewModel::class.java]
    val state by storageViewModel.state.collectAsState()
    val snackbarHostState = remember { SnackbarHostState() }
    var pending by remember { mutableStateOf<PendingDelete?>(null) }
    // Every group and every media file list starts collapsed; the user opens what they want.
    val expandedGroups = remember { mutableStateMapOf<StorageGroup, Boolean>() }
    val mediaExpanded = remember { mutableStateMapOf<GeneratedMedia.Type, Boolean>() }
    var viewing by remember { mutableStateOf<GeneratedMedia.MediaFile?>(null) }
    var pendingMedia by remember { mutableStateOf<GeneratedMedia.MediaFile?>(null) }
    val busy = state.scanning || state.deleting

    LaunchedEffect(Unit) {
        storageViewModel.messages.collect { message ->
            val text = when (message) {
                is StorageViewModel.Message.Freed -> context.getString(R.string.storage_freed, formatSize(context, message.bytes))
                is StorageViewModel.Message.InUse -> context.getString(R.string.storage_in_use_message, message.item.displayName(context))
                StorageViewModel.Message.ModelRunning -> context.getString(R.string.storage_model_running_message)
                StorageViewModel.Message.Failed -> context.getString(R.string.storage_delete_failed)
                is StorageViewModel.Message.Saved -> context.getString(when (message.type) {
                    GeneratedMedia.Type.AUDIO -> R.string.storage_media_saved_music
                    GeneratedMedia.Type.VIDEO -> R.string.storage_media_saved_movies
                    GeneratedMedia.Type.IMAGE -> R.string.storage_media_saved_pictures
                })
                StorageViewModel.Message.SaveFailed -> context.getString(R.string.storage_media_save_failed)
            }
            snackbarHostState.showSnackbar(text)
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(stringResource(R.string.storage_title)) },
                navigationIcon = {
                    IconButton(onClick = onNavigateBack, modifier = Modifier.size(48.dp)) {
                        Icon(
                            Icons.Default.ArrowBack,
                            contentDescription = stringResource(R.string.content_description_back),
                            tint = MaterialTheme.colorScheme.onSurface
                        )
                    }
                }
            )
        },
        snackbarHost = { SnackbarHost(snackbarHostState) }
    ) { paddingValues ->
        val shareFailed = stringResource(R.string.storage_media_share_failed)
        val shareTitle = stringResource(R.string.storage_media_share)
        val scope = rememberCoroutineScope()
        val mediaActions = MediaActions(
            files = state.media,
            expanded = mediaExpanded,
            onToggle = { type ->
                val open = mediaExpanded[type] != true
                mediaExpanded[type] = open
                if (open) storageViewModel.loadMedia(type)
            },
            onOpen = { viewing = it },
            onShare = { media ->
                val intent = GeneratedMedia.shareIntent(context, media.file, shareTitle)
                if (intent != null) context.startActivity(intent)
                else scope.launch { snackbarHostState.showSnackbar(shareFailed) }
            },
            onSave = { storageViewModel.saveMedia(it) },
            onDelete = { pendingMedia = it }
        )
        val scan = state.scan
        val groups = remember(scan) {
            scan?.items.orEmpty().groupBy { it.group }
                .map { (group, items) -> Triple(group, items.sortedByDescending { it.bytes }, scan?.groupTotals?.get(group) ?: 0L) }
                .sortedByDescending { it.third }
        }
        LazyColumn(
            modifier = Modifier.fillMaxSize().padding(paddingValues),
            contentPadding = PaddingValues(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            item(key = "summary") {
                Card(modifier = Modifier.fillMaxWidth()) {
                    Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        val total = scan?.totalBytes
                        Text(
                            text = if (total != null) stringResource(R.string.storage_total, formatSize(context, total))
                            else stringResource(R.string.storage_calculating),
                            style = MaterialTheme.typography.titleLarge
                        )
                        if (total != null) {
                            Text(
                                text = stringResource(R.string.storage_free, formatSize(context, state.freeBytes)),
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }
                        if (busy) {
                            Spacer(modifier = Modifier.height(8.dp))
                            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        }
                    }
                }
            }
            groups.forEach { (group, items, groupTotal) ->
                item(key = group.name) {
                    StorageGroupCard(
                        group = group,
                        items = items,
                        total = groupTotal,
                        expanded = expandedGroups[group] == true,
                        enabled = !busy,
                        onToggle = { expandedGroups[group] = expandedGroups[group] != true },
                        media = mediaActions,
                        onDelete = { pending = PendingDelete(listOf(it), null) },
                        onDeleteAll = { deletable -> pending = PendingDelete(deletable, group) }
                    )
                }
            }
        }
    }

    viewing?.let { media ->
        GeneratedMediaViewer(
            media = media,
            onDismiss = { viewing = null },
            onShare = {
                GeneratedMedia.shareIntent(context, media.file, context.getString(R.string.storage_media_share))?.let(context::startActivity)
            },
            onSave = { storageViewModel.saveMedia(media) },
            onDelete = { viewing = null; pendingMedia = media }
        )
    }

    pendingMedia?.let { media ->
        AlertDialog(
            onDismissRequest = { pendingMedia = null },
            title = { Text(stringResource(R.string.storage_delete_title, media.name)) },
            text = { Text(stringResource(R.string.storage_delete_files_message, media.name, formatSize(context, media.bytes))) },
            confirmButton = {
                TextButton(
                    onClick = {
                        pendingMedia = null
                        storageViewModel.deleteMedia(media)
                    },
                    colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error)
                ) { Text(stringResource(R.string.delete)) }
            },
            dismissButton = {
                TextButton(onClick = { pendingMedia = null }) { Text(stringResource(R.string.cancel)) }
            }
        )
    }

    pending?.let { request ->
        val size = formatSize(context, request.items.sumOf { it.bytes })
        val group = request.group
        val single = request.items.singleOrNull()
        AlertDialog(
            onDismissRequest = { pending = null },
            title = {
                Text(
                    if (group != null) stringResource(R.string.storage_delete_all_title, stringResource(groupTitle(group)))
                    else stringResource(R.string.storage_delete_title, single?.displayName(context).orEmpty())
                )
            },
            text = {
                Text(
                    if (group != null) stringResource(R.string.storage_delete_all_message, size, stringResource(groupTitle(group)))
                    else single?.let { deleteMessage(context, it, size) }.orEmpty()
                )
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        pending = null
                        storageViewModel.delete(request.items, downloadViewModel)
                    },
                    colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error)
                ) { Text(stringResource(R.string.delete)) }
            },
            dismissButton = {
                TextButton(onClick = { pending = null }) { Text(stringResource(R.string.cancel)) }
            }
        )
    }
}

@Composable
private fun StorageGroupCard(
    group: StorageGroup,
    items: List<StorageItem>,
    total: Long,
    expanded: Boolean,
    enabled: Boolean,
    onToggle: () -> Unit,
    media: MediaActions,
    onDelete: (StorageItem) -> Unit,
    onDeleteAll: (List<StorageItem>) -> Unit
) {
    val context = LocalContext.current
    val deletable = items.filter { it.kind != StorageKind.READ_ONLY }
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth().clickable(onClick = onToggle),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = stringResource(groupTitle(group)),
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.weight(1f)
                )
                Text(
                    text = formatSize(context, total),
                    style = MaterialTheme.typography.titleSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Icon(
                    imageVector = if (expanded) Icons.Default.KeyboardArrowUp else Icons.Default.KeyboardArrowDown,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            groupDescription(group)?.let {
                Text(stringResource(it), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            if (expanded) {
                items.forEach { item ->
                    StorageItemRow(item = item, enabled = enabled, media = media, onDelete = { onDelete(item) })
                }
                if (deletable.size > 1) {
                    TextButton(
                        onClick = { onDeleteAll(deletable) },
                        enabled = enabled,
                        colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error),
                        modifier = Modifier.align(Alignment.End)
                    ) { Text(stringResource(R.string.storage_delete_all)) }
                }
            }
        }
    }
}

@Composable
private fun StorageItemRow(item: StorageItem, enabled: Boolean, media: MediaActions, onDelete: () -> Unit) {
    val context = LocalContext.current
    val details = buildList {
        add(formatSize(context, item.bytes))
        item.progress?.let { add(stringResource(R.string.storage_partial_percent, (it * 100).toInt())) }
        categoryTitle(item.category)?.let { add(stringResource(it)) }
        item.imageKind?.let { add(imageExtraLabel(it)) }
        item.location?.let { add(it) }
    }
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface)
    ) {
        val mediaType = item.media
        val mediaOpen = mediaType != null && media.expanded[mediaType] == true
        Row(
            modifier = Modifier.fillMaxWidth()
                .then(if (mediaType != null) Modifier.clickable { media.onToggle(mediaType) } else Modifier)
                .padding(start = 16.dp, top = 8.dp, bottom = 8.dp, end = 4.dp).heightIn(min = 48.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = item.displayName(context),
                    style = MaterialTheme.typography.bodyLarge,
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = details.joinToString(" · "),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                item.detailRes?.let {
                    Text(stringResource(it), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            if (item.kind != StorageKind.READ_ONLY) {
                IconButton(onClick = onDelete, enabled = enabled) {
                    Icon(Icons.Outlined.Delete, contentDescription = stringResource(R.string.delete), tint = MaterialTheme.colorScheme.error)
                }
            }
            if (mediaType != null) {
                Icon(
                    imageVector = if (mediaOpen) Icons.Default.KeyboardArrowUp else Icons.Default.KeyboardArrowDown,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.padding(end = 8.dp)
                )
            }
        }
        if (mediaType != null && mediaOpen) {
            val files = media.files[mediaType]
            Column(modifier = Modifier.fillMaxWidth().padding(bottom = 8.dp)) {
                when {
                    files == null -> LinearProgressIndicator(modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp))
                    files.isEmpty() -> Text(
                        text = stringResource(R.string.storage_media_empty),
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp)
                    )
                    else -> files.forEach { file -> MediaFileRow(file, enabled, media) }
                }
            }
        }
    }
}

/** One generated file: tap to play or view; Share, Save to device and Delete in its menu. */
@Composable
private fun MediaFileRow(file: GeneratedMedia.MediaFile, enabled: Boolean, media: MediaActions) {
    val context = LocalContext.current
    var menuOpen by remember { mutableStateOf(false) }
    val details = remember(file) {
        buildList {
            add(DateUtils.formatDateTime(context, file.modified,
                DateUtils.FORMAT_SHOW_DATE or DateUtils.FORMAT_SHOW_TIME or DateUtils.FORMAT_ABBREV_MONTH))
            file.durationMs?.takeIf { it > 0 }?.let { add(DateUtils.formatElapsedTime(it / 1000)) }
            if (file.type != GeneratedMedia.Type.AUDIO && file.width != null && file.height != null) add("${file.width}×${file.height}")
            add(formatSize(context, file.bytes))
        }.joinToString(" · ")
    }
    Row(
        modifier = Modifier.fillMaxWidth().clickable { media.onOpen(file) }.padding(start = 16.dp, end = 4.dp, top = 4.dp, bottom = 4.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            modifier = Modifier.size(48.dp).clip(RoundedCornerShape(8.dp)),
            contentAlignment = Alignment.Center
        ) {
            if (file.type == GeneratedMedia.Type.IMAGE) {
                AsyncImage(model = file.file, contentDescription = null, contentScale = ContentScale.Crop, modifier = Modifier.fillMaxSize())
            } else {
                Icon(
                    imageVector = if (file.type == GeneratedMedia.Type.VIDEO) Icons.Default.Movie else Icons.Default.MusicNote,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary
                )
            }
        }
        Spacer(modifier = Modifier.width(12.dp))
        Column(modifier = Modifier.weight(1f)) {
            Text(file.name, style = MaterialTheme.typography.bodyMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text(details, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Box {
            IconButton(onClick = { menuOpen = true }) {
                Icon(Icons.Default.MoreVert, contentDescription = stringResource(R.string.more_options))
            }
            DropdownMenu(expanded = menuOpen, onDismissRequest = { menuOpen = false }) {
                DropdownMenuItem(
                    text = { Text(stringResource(R.string.storage_media_share)) },
                    onClick = { menuOpen = false; media.onShare(file) }
                )
                DropdownMenuItem(
                    text = { Text(stringResource(R.string.storage_media_save)) },
                    onClick = { menuOpen = false; media.onSave(file) }
                )
                DropdownMenuItem(
                    text = { Text(stringResource(R.string.delete), color = MaterialTheme.colorScheme.error) },
                    enabled = enabled,
                    onClick = { menuOpen = false; media.onDelete(file) }
                )
            }
        }
    }
}

private fun formatSize(context: Context, bytes: Long): String = Formatter.formatShortFileSize(context, bytes)

@StringRes
private fun groupTitle(group: StorageGroup): Int = when (group) {
    StorageGroup.DOWNLOADED -> R.string.storage_group_downloaded
    StorageGroup.PARTIAL -> R.string.storage_group_partial
    StorageGroup.OLD_MODELS -> R.string.storage_group_old_models
    StorageGroup.IMPORTED -> R.string.storage_group_imported
    StorageGroup.CREATED -> R.string.storage_group_created
    StorageGroup.CACHES -> R.string.storage_group_caches
    StorageGroup.APP_DATA -> R.string.storage_group_app_data
}

@StringRes
private fun groupDescription(group: StorageGroup): Int? = when (group) {
    StorageGroup.OLD_MODELS -> R.string.storage_group_old_models_desc
    StorageGroup.CACHES -> R.string.storage_group_caches_desc
    StorageGroup.APP_DATA -> R.string.storage_group_app_data_desc
    else -> null
}

/** The AI Models tab a catalog or imported model belongs to. */
@StringRes
private fun categoryTitle(category: String?): Int? = when (category) {
    "multimodal" -> R.string.vision_models
    "text" -> R.string.text_models
    "asr" -> R.string.asr_models
    "tts" -> R.string.tts_models
    "embedding" -> R.string.embedding_models
    "image_generation", "qnn_npu", "mnn_cpu" -> R.string.image_generation_models
    "image_upscale" -> R.string.image_upscale_models_title
    InpaintModels.CATEGORY -> R.string.image_inpainting_models_title
    com.llmhub.llmhub.data.BgRemovalModels.CATEGORY -> R.string.bg_removal_models_title
    "music_generation" -> R.string.music_generation_models
    "video_generation" -> R.string.video_generation_models
    else -> null
}

/** What the confirm dialog says a delete of [item] does. */
private fun deleteMessage(context: Context, item: StorageItem, size: String): String {
    val name = item.displayName(context)
    return when (item.kind) {
        StorageKind.CATALOG_MODEL -> if (item.group == StorageGroup.PARTIAL) context.getString(R.string.storage_delete_partial_message, name, size)
            else context.getString(R.string.storage_delete_model_message, name, size)
        StorageKind.IMPORTED_MODEL, StorageKind.IMAGE_EXTRA -> context.getString(R.string.storage_delete_imported_message, name, size)
        StorageKind.CACHE -> context.getString(R.string.storage_delete_cache_message, name, size)
        else -> context.getString(R.string.storage_delete_files_message, name, size)
    }
}
