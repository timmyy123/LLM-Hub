package com.llmhub.llmhub.viewmodels

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.llmhub.llmhub.LlmHubApplication
import com.llmhub.llmhub.data.AppStorage
import com.llmhub.llmhub.data.DownloadedModelsRecord
import com.llmhub.llmhub.data.GeneratedMedia
import com.llmhub.llmhub.data.MagentaRealtime
import com.llmhub.llmhub.data.ModelData
import com.llmhub.llmhub.data.StorageItem
import com.llmhub.llmhub.data.StorageKind
import com.llmhub.llmhub.data.StorageScan
import com.llmhub.llmhub.embedding.RagServiceManager
import com.llmhub.llmhub.imagegen.ImageExtrasStore
import com.llmhub.llmhub.service.MagentaLiveService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

/** Settings > Storage: scans what the app stores off the main thread and deletes what the user picks. */
class StorageViewModel(application: Application) : AndroidViewModel(application) {
    data class UiState(
        val scan: StorageScan? = null,
        val scanning: Boolean = true,
        val deleting: Boolean = false,
        val freeBytes: Long = 0L,
        /** Files of the generated music, video and image rows the user opened, newest first. */
        val media: Map<GeneratedMedia.Type, List<GeneratedMedia.MediaFile>> = emptyMap()
    )

    sealed class Message {
        data class Freed(val bytes: Long) : Message()
        data class InUse(val item: StorageItem) : Message()
        object ModelRunning : Message()
        object Failed : Message()
        data class Saved(val type: GeneratedMedia.Type) : Message()
        object SaveFailed : Message()
    }

    private val app = application
    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state.asStateFlow()
    private val _messages = MutableSharedFlow<Message>(extraBufferCapacity = 4)
    val messages: SharedFlow<Message> = _messages.asSharedFlow()
    private var scanJob: Job? = null

    init {
        refresh(showProgress = true)
    }

    /** Scans again. The first scan shows each group as soon as it is counted; later ones replace the list at the end. */
    private fun refresh(showProgress: Boolean): Job {
        scanJob?.cancel()
        _state.update { it.copy(scanning = true) }
        return viewModelScope.launch {
            val scan = withContext(Dispatchers.IO) {
                AppStorage.scan(app) { partial -> if (showProgress) _state.update { it.copy(scan = partial) } }
            }
            _state.update { it.copy(scan = scan, scanning = false, freeBytes = app.filesDir.usableSpace) }
            _state.value.media.keys.forEach { loadMedia(it) }
        }.also { scanJob = it }
    }

    /** Lists the files of a generated music, video or image row (again after a change), off the main thread. */
    fun loadMedia(type: GeneratedMedia.Type) {
        viewModelScope.launch {
            val known = _state.value.media[type].orEmpty().associateBy { it.file.path }
            val files = withContext(Dispatchers.IO) { GeneratedMedia.list(app, type, known) }
            _state.update { it.copy(media = it.media + (type to files)) }
        }
    }

    /** Deletes one generated file, then counts again. */
    fun deleteMedia(file: GeneratedMedia.MediaFile) {
        val current = _state.value
        if (current.scanning || current.deleting) return
        viewModelScope.launch {
            _state.update { it.copy(deleting = true) }
            val ok = withContext(Dispatchers.IO) { AppStorage.delete(app, file.file) }
            refresh(showProgress = false).join()
            _state.update { it.copy(deleting = false) }
            _messages.emit(if (ok) Message.Freed(file.bytes) else Message.Failed)
        }
    }

    /** Copies a generated file to the device's Music, Movies or Pictures. */
    fun saveMedia(file: GeneratedMedia.MediaFile) {
        viewModelScope.launch {
            val ok = withContext(Dispatchers.IO) { GeneratedMedia.saveToDevice(app, file) }
            _messages.emit(if (ok) Message.Saved(file.type) else Message.SaveFailed)
        }
    }

    /** Models loaded or running now: the chat model, the embedding model, and Magenta while it plays live. */
    private fun modelsInUse(): Set<String> = buildSet {
        (app as? LlmHubApplication)?.inferenceService?.getCurrentlyLoadedModel()?.name?.let(::add)
        RagServiceManager.getInstance(app).loadedEmbeddingModelName()?.let(::add)
        if (MagentaLiveService.state.value.active) ModelData.models.filter { MagentaRealtime.isModel(it.name) }.forEach { add(it.name) }
    }

    private fun blockedBy(item: StorageItem, inUse: Set<String>): Message? = when {
        item.kind == StorageKind.CATALOG_MODEL || item.kind == StorageKind.IMPORTED_MODEL ->
            if (item.modelName in inUse) Message.InUse(item) else null
        // Runtime libraries and caches may be open while a model runs.
        item.kind == StorageKind.CACHE -> if (inUse.isNotEmpty()) Message.ModelRunning else null
        // Magenta's live session writes its recording into the music folder.
        item.key == AppStorage.MUSIC_KEY && MagentaLiveService.state.value.active -> Message.InUse(item)
        else -> null
    }

    /**
     * Deletes [items]. Catalog and imported models go through [downloads].deleteModel, so the download record and the
     * model lists stay right; nothing is deleted when one of the items is in use.
     */
    fun delete(items: List<StorageItem>, downloads: ModelDownloadViewModel) {
        val current = _state.value
        val scan = current.scan
        if (current.scanning || current.deleting || scan == null) return
        val targets = items.filter { it.kind != StorageKind.READ_ONLY }
        if (targets.isEmpty()) return
        val inUse = modelsInUse()
        targets.firstNotNullOfOrNull { blockedBy(it, inUse) }?.let { _messages.tryEmit(it); return }

        viewModelScope.launch {
            _state.update { it.copy(deleting = true) }
            var ok = true
            for (item in targets) {
                ok = when (item.kind) {
                    StorageKind.CATALOG_MODEL -> deleteCatalogModel(item, scan, downloads)
                    StorageKind.IMPORTED_MODEL -> deleteImportedModel(item, scan, downloads)
                    StorageKind.IMAGE_EXTRA -> deleteImageExtra(item)
                    else -> withContext(Dispatchers.IO) { item.files.map { AppStorage.delete(app, it) }.all { it } }
                } && ok
            }
            refresh(showProgress = false).join()
            val after = _state.value.scan?.totalBytes
            val before = scan.totalBytes
            _state.update { it.copy(deleting = false) }
            _messages.emit(if (ok) Message.Freed(if (before != null && after != null) (before - after).coerceAtLeast(0L) else 0L) else Message.Failed)
        }
    }

    private suspend fun deleteCatalogModel(item: StorageItem, scan: StorageScan, downloads: ModelDownloadViewModel): Boolean {
        val model = ModelData.models.firstOrNull { it.name == item.modelName } ?: return false
        // The download list must hold the model for deleteModel to update the saved record.
        val listed = withTimeoutOrNull(10_000) { downloads.models.first { list -> list.any { it.name == model.name } } } != null
        if (listed) downloads.deleteModel(model)?.join()
        return withContext(Dispatchers.IO) {
            if (!listed) {
                // The list did not load in time: update the record here, as deleteModel would.
                DownloadedModelsRecord.set(app, model.name, false)
                DownloadedModelsRecord.setStarted(app, model.name, false)
            }
            // Files deleteModel leaves behind (an older folder or file name of this model), unless another model uses them.
            val ok = item.files.filter { AppStorage.exists(it) && !AppStorage.usedByOthers(scan, item.key, it) }
                .map { AppStorage.delete(app, it) }.all { it }
            // Another catalog model that shared a deleted file (the Gemma 4 projectors share mmproj-F16.gguf) and has
            // no files left is no longer downloaded.
            val deleted = item.files.filterNot { AppStorage.exists(it) }.map { it.path }.toSet()
            scan.owners.forEach { (key, paths) ->
                if (key != item.key && key.startsWith("catalog:") && paths.any { it.path in deleted } && paths.none { AppStorage.exists(it) }) {
                    DownloadedModelsRecord.set(app, key.removePrefix("catalog:"), false)
                }
            }
            ok
        }
    }

    private suspend fun deleteImportedModel(item: StorageItem, scan: StorageScan, downloads: ModelDownloadViewModel): Boolean {
        val name = item.modelName ?: return false
        val listed = withTimeoutOrNull(10_000) {
            downloads.models.first { list -> list.any { it.name == name && it.source == "Custom" } }
        }?.firstOrNull { it.name == name && it.source == "Custom" }
        // deleteModel removes the entry and the copied model file; an extracted image model's folder is removed below.
        if (listed != null) downloads.deleteModel(listed) else withContext(Dispatchers.IO) { AppStorage.removeImportedEntry(app, name) }
        return withContext(Dispatchers.IO) {
            item.files.filter { AppStorage.exists(it) && !AppStorage.usedByOthers(scan, item.key, it) }
                .map { AppStorage.delete(app, it) }.all { it }
        }
    }

    /** Same as removing the file in Image Generator's Image modifiers panel. */
    private suspend fun deleteImageExtra(item: StorageItem): Boolean = withContext(Dispatchers.IO) {
        val store = ImageExtrasStore(app)
        val options = store.load()
        val asset = options.assets.firstOrNull { it.id == item.extraId } ?: return@withContext true
        store.save(options.copy(assets = options.assets.filterNot { it.id == asset.id }))
        store.remove(asset)
        true
    }
}
