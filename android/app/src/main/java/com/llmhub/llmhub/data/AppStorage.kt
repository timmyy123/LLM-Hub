package com.llmhub.llmhub.data

import android.content.Context
import android.net.Uri
import android.os.Environment
import androidx.annotation.StringRes
import com.google.gson.Gson
import com.llmhub.llmhub.R
import com.llmhub.llmhub.imagegen.ImageExtrasStore
import org.json.JSONArray
import java.io.File
import java.nio.file.Files
import java.nio.file.LinkOption

/** The groups of Settings > Storage. The screen sorts them by size. */
enum class StorageGroup { DOWNLOADED, PARTIAL, OLD_MODELS, IMPORTED, CREATED, CACHES, APP_DATA }

/** How an item of Settings > Storage is deleted. */
enum class StorageKind {
    /** A catalog model: deleted through ModelDownloadViewModel.deleteModel, so the download record stays right. */
    CATALOG_MODEL,
    /** An Import External Model entry: the entry is removed together with the app's copy of its files. */
    IMPORTED_MODEL,
    /** A file imported for Image Generator (checkpoint, LoRA...): removed from its list together with the file. */
    IMAGE_EXTRA,
    /** Plain files and folders the user made or the app keeps for them. */
    FILES,
    /** Files the app makes again when needed. Deleted only while no model is running. */
    CACHE,
    /** Shown for information only: chats and settings are never deleted from Settings > Storage. */
    READ_ONLY
}

/** One row of Settings > Storage. */
data class StorageItem(
    val key: String,
    val group: StorageGroup,
    val kind: StorageKind,
    /** Shown as it is: a model name, or a file or folder name. Null when [labelRes] names the item. */
    val name: String? = null,
    @StringRes val labelRes: Int? = null,
    val labelArg: String? = null,
    @StringRes val detailRes: Int? = null,
    /** The folder a leftover file is in (e.g. "sd_models"), shown under its name. */
    val location: String? = null,
    val bytes: Long = 0L,
    val files: List<File> = emptyList(),
    val modelName: String? = null,
    val category: String? = null,
    val imageKind: String? = null,
    /** Share of an unfinished download that is on disk (0 to 1). */
    val progress: Float? = null,
    val extraId: String? = null,
    /** Generated music, videos or images: the row opens into a list of its files (GeneratedMedia). */
    val media: GeneratedMedia.Type? = null
) {
    fun displayName(context: Context): String = when {
        labelRes != null && labelArg != null -> context.getString(labelRes, labelArg)
        labelRes != null -> context.getString(labelRes)
        else -> name.orEmpty()
    }
}

/**
 * A scan of everything the app stores. [owners] lists the existing files of every catalog and imported model
 * ("catalog:<name>", "imported:<name>"), so a delete never removes a file another model still uses.
 * [totalBytes] is null while the scan is still running.
 */
data class StorageScan(
    val items: List<StorageItem>,
    val groupTotals: Map<StorageGroup, Long>,
    val totalBytes: Long?,
    val owners: Map<String, List<File>> = emptyMap()
)

/**
 * Finds everything LLM Hub stores (models, imports, files it made, caches, chats and settings) for Settings > Storage,
 * and deletes files without following links. Every location here is one the app writes; see the comments per group.
 */
object AppStorage {
    const val MUSIC_KEY = "created:music"

    /** Folders in files/ that hold model downloads. A file or folder in them that no model uses is a leftover. */
    private val MODEL_ROOTS = listOf("models", "sd_models", "sd_downloads", "upscaler_models", InpaintModels.DIR, BgRemovalModels.DIR, "image_generator", "image_extras")

    /** Music Generator's output folders in cache/ (MusicGeneratorBackend, MagentaLiveService). */
    private val MUSIC_CACHE_DIRS = GeneratedMedia.MUSIC_CACHE_DIRS

    private fun safeName(name: String) = name.replace(" ", "_").replace(Regex("[^a-zA-Z0-9_.-]"), "")

    fun exists(file: File): Boolean = Files.exists(file.toPath(), LinkOption.NOFOLLOW_LINKS)

    /** Bytes in [file], without following links (Magenta's work folder links to its model, for example). */
    fun sizeOf(file: File): Long {
        val path = file.toPath()
        if (Files.isSymbolicLink(path) || !exists(file)) return 0L
        if (file.isDirectory) return file.listFiles()?.sumOf { sizeOf(it) } ?: 0L
        return file.length()
    }

    /**
     * Every file or folder a catalog model may use, finished or partly downloaded. Mirrors where ModelDownloader saves
     * a model and what ModelDownloadViewModel.deleteModel removes.
     */
    fun catalogModelPaths(context: Context, model: LLMModel, modelsListing: List<File>): List<File> {
        val files = context.filesDir
        val models = File(files, "models")
        val underscored = model.name.replace(" ", "_")
        val bundle = model.isVideoGenerationModel() || (model.additionalFiles.isNotEmpty() &&
            (model.modelFormat in setOf("onnx", "gguf", "tflite") || model.category == "music_generation"))
        return when {
            // Stable Diffusion: extracted into sd_models/<name>; a partial ZIP waits in sd_downloads.
            model.modelFormat in setOf("qnn_npu", "mnn_cpu", "litert_npu") || model.category == "image_generation" -> listOf(
                File(files, "sd_models/$underscored"),
                File(files, "sd_downloads/$underscored.zip"),
                File(context.cacheDir, "sd_downloads/$underscored.zip")
            )
            SingleTfliteModels.handles(model) -> listOf(SingleTfliteModels.modelDir(context, model), SingleTfliteModels.downloadFile(context, model))
            // Upscalers download into models/ and are then moved into upscaler_models/<safe name>.
            model.category == "image_upscale" -> listOf(
                File(files, "upscaler_models/" + model.name.replace(Regex("[^a-zA-Z0-9_\\-]"), "_")),
                File(models, model.localFileName())
            )
            model.modelFormat == "image_generator" -> listOf(File(files, "image_generator/bins"))
            else -> buildList {
                // Multi-file bundles live in models/<safe name>; single files in models/, with .part/.tmp partials beside them.
                add(File(models, safeName(model.name)))
                add(File(models, model.localFileName()))
                add(File(models, "$underscored.gguf")) // the old file name
                if (!bundle) modelsListing.filterTo(this) {
                    model.matchesOwnModelFile(it.name) && (it.name.endsWith(".part") || it.name.endsWith(".tmp"))
                }
            }
        }.distinctBy { it.path }
    }

    /** Where an imported model's files can be: the app's copy, its projector folder, an extracted image model. */
    private fun importedModelPaths(context: Context, model: LLMModel): List<File> {
        val models = File(context.filesDir, "models")
        return listOf(
            File(models, model.localFileName()),
            File(models, safeName(model.name)),
            File(context.filesDir, "sd_models/" + model.name.replace(" ", "_"))
        ).distinctBy { it.path }
    }

    /** The imported models saved by ModelDownloadViewModel (model_prefs / imported_models). */
    private fun importedModels(context: Context): List<LLMModel> {
        val json = context.getSharedPreferences("model_prefs", Context.MODE_PRIVATE).getString("imported_models", null) ?: return emptyList()
        return runCatching { Gson().fromJson(json, Array<LLMModel>::class.java).toList() }.getOrDefault(emptyList())
    }

    /** Removes an imported model's entry when the download list could not do it (it never loaded). */
    fun removeImportedEntry(context: Context, name: String) {
        val prefs = context.getSharedPreferences("model_prefs", Context.MODE_PRIVATE)
        val json = prefs.getString("imported_models", null) ?: return
        val array = runCatching { JSONArray(json) }.getOrNull() ?: return
        val kept = JSONArray()
        for (i in 0 until array.length()) {
            val entry = array.optJSONObject(i) ?: continue
            if (entry.optString("name") != name) kept.put(entry)
        }
        prefs.edit().putString("imported_models", kept.toString()).apply()
    }

    /**
     * Scans everything. [onProgress] gets the items found so far after each group, so the screen can fill in.
     * Runs on the calling thread: call it off the main thread.
     */
    suspend fun scan(context: Context, onProgress: (StorageScan) -> Unit = {}): StorageScan {
        val filesDir = context.filesDir
        val modelsDir = File(filesDir, "models")
        val items = mutableListOf<StorageItem>()
        val owners = linkedMapOf<String, List<File>>()
        // Every path a model may use, existing or not: what is left in the model folders after these is a leftover.
        val claimed = HashSet<String>()
        val sizes = HashMap<String, Long>()
        fun size(file: File) = sizes.getOrPut(file.path) { sizeOf(file) }
        fun bytesOf(files: List<File>) = uniqueTopLevel(files).sumOf { size(it) }
        fun publish() = onProgress(StorageScan(items.toList(), groupTotals(items, ::size), null))

        // Chats and settings, shown read-only: the Room database (LlmHubDatabase) and the settings stores.
        val database = context.getDatabasePath("llmhub_database")
        val databaseFiles = listOf("", "-wal", "-shm", "-journal").map { File(database.path + it) }.filter { exists(it) }
        items += StorageItem("data:chats", StorageGroup.APP_DATA, StorageKind.READ_ONLY, labelRes = R.string.storage_item_chat_database,
            bytes = bytesOf(databaseFiles), files = databaseFiles)
        val settingsFiles = listOf(File(context.dataDir, "shared_prefs"), File(filesDir, "datastore")).filter { exists(it) }
        items += StorageItem("data:settings", StorageGroup.APP_DATA, StorageKind.READ_ONLY, labelRes = R.string.storage_item_settings,
            bytes = bytesOf(settingsFiles), files = settingsFiles)
        publish()

        // Catalog models: finished downloads (as the download record says) and unfinished ones (bytes on disk).
        val listing = modelsDir.listFiles()?.toList().orEmpty()
        val downloaded = DownloadedModelsRecord.names(context)
        val found = ModelData.models.filterNot { it.isSystemManaged() }.mapNotNull { model ->
            val paths = catalogModelPaths(context, model, listing)
            paths.mapTo(claimed) { it.path }
            val existing = paths.filter { exists(it) }
            if (existing.isEmpty()) return@mapNotNull null
            owners["catalog:${model.name}"] = existing
            val isDownloaded = downloaded?.contains(model.name) ?: model.localDownloadState(context).isDownloaded
            Triple(model, existing, isDownloaded)
        }
        val downloadedPaths = found.filter { it.third }.flatMap { it.second }.map { it.path }.toSet()
        found.forEach { (model, existing, isDownloaded) ->
            val key = "catalog:${model.name}"
            val bytes = bytesOf(existing)
            if (bytes <= 0L) return@forEach
            // A model whose only files belong to a downloaded model (projectors with the same file name) is not
            // an unfinished download of its own.
            if (!isDownloaded && existing.all { it.path in downloadedPaths }) return@forEach
            items += StorageItem(
                key = key,
                group = if (isDownloaded) StorageGroup.DOWNLOADED else StorageGroup.PARTIAL,
                kind = StorageKind.CATALOG_MODEL,
                name = model.name,
                bytes = bytes,
                files = existing,
                modelName = model.name,
                category = model.category,
                progress = if (isDownloaded || model.sizeBytes <= 0L) null else (bytes.toFloat() / model.sizeBytes).coerceIn(0f, 0.999f)
            )
        }
        publish()

        // Imported models (Import External Model) and files imported for Image Generator (files/image_extras).
        importedModels(context).forEach { model ->
            runCatching {
                val paths = importedModelPaths(context, model)
                paths.mapTo(claimed) { it.path }
                val existing = paths.filter { exists(it) }
                val key = "imported:${model.name}"
                owners[key] = existing
                items += StorageItem(key, StorageGroup.IMPORTED, StorageKind.IMPORTED_MODEL, name = model.name,
                    bytes = bytesOf(existing), files = existing, modelName = model.name, category = model.category)
            }
        }
        ImageExtrasStore(context).load().assets.filter { it.path.isNotBlank() }.forEach { asset ->
            val file = File(asset.path)
            claimed += file.path
            val existing = listOfNotNull(file.takeIf { exists(it) })
            items += StorageItem("extra:${asset.id}", StorageGroup.IMPORTED, StorageKind.IMAGE_EXTRA, name = asset.name,
                bytes = bytesOf(existing), files = existing, imageKind = asset.kind, extraId = asset.id)
        }
        publish()

        // Leftovers in the model folders: files and folders no catalog or imported model uses (models dropped from
        // the list, models for another chip, removed formats), and an interrupted move from the SD card.
        val claimedRoots = claimed.toList()
        fun isClaimed(file: File) = file.path in claimed || claimedRoots.any { it.startsWith(file.path + "/") }
        MODEL_ROOTS.forEach { rootName ->
            File(filesDir, rootName).listFiles()?.forEach { child ->
                if (isClaimed(child)) return@forEach
                val bytes = size(child)
                if (bytes > 0L) items += StorageItem("orphan:${child.path}", StorageGroup.OLD_MODELS, StorageKind.FILES,
                    name = child.name, location = rootName, bytes = bytes, files = listOf(child))
            }
        }
        File(filesDir, "models.moving").takeIf { exists(it) }?.let { moving ->
            items += StorageItem("orphan:${moving.path}", StorageGroup.OLD_MODELS, StorageKind.FILES, name = moving.name,
                location = "files", bytes = size(moving), files = listOf(moving))
        }
        publish()

        // What the features made: videos (VideoGenEngine), music and sound effects (MusicGeneratorBackend,
        // MagentaLiveService), images (Image Generator, Image Upscale), shared Object Eraser photos, custom voices, Agent's Termux output, and chat attachments
        // (files/images, files/attachments, voice messages in Android/data/.../files/Music) no chat uses anymore.
        fun addCreated(key: String, @StringRes label: Int, files: List<File>, labelArg: String? = null, @StringRes detail: Int? = null,
                       media: GeneratedMedia.Type? = null) {
            val existing = files.filter { exists(it) }
            val bytes = bytesOf(existing)
            if (bytes > 0L) items += StorageItem(key, StorageGroup.CREATED, StorageKind.FILES, labelRes = label, labelArg = labelArg,
                detailRes = detail, bytes = bytes, files = existing, media = media)
        }
        val externalFiles = context.getExternalFilesDir(null)
        addCreated("created:videos", R.string.storage_item_videos, GeneratedMedia.folders(context, GeneratedMedia.Type.VIDEO),
            media = GeneratedMedia.Type.VIDEO)
        addCreated(MUSIC_KEY, R.string.storage_item_music, GeneratedMedia.folders(context, GeneratedMedia.Type.AUDIO),
            media = GeneratedMedia.Type.AUDIO)
        addCreated("created:images", R.string.storage_item_images, GeneratedMedia.folders(context, GeneratedMedia.Type.IMAGE),
            media = GeneratedMedia.Type.IMAGE)
        addCreated("created:erased", R.string.storage_item_erased_photos, listOf(File(context.cacheDir, "inpaint")))
        addCreated("created:cutouts", R.string.storage_item_cutout_photos, listOf(File(context.cacheDir, "bg_removal")))
        addCreated("created:pocket_voices", R.string.storage_item_custom_voices, listOf(File(filesDir, "pocket-voices")), "Pocket TTS")
        addCreated("created:supertonic_voices", R.string.storage_item_custom_voices, listOf(File(filesDir, "supertonic-voices")), "Supertonic")
        addCreated("created:agent_output", R.string.storage_item_agent_output,
            listOfNotNull(externalFiles?.let { File(it, "termux_results") }) +
                (filesDir.listFiles { f -> f.isFile && f.name.startsWith("termux_out_") }?.toList().orEmpty()))
        val referenced = HashSet<String>()
        runCatching { LlmHubDatabase.getDatabase(context).messageDao().getAttachmentPaths() }.getOrDefault(emptyList()).forEach { path ->
            referenced += path.substringAfterLast('/')
            runCatching { Uri.parse(path).lastPathSegment }.getOrNull()?.let { referenced += it }
        }
        val attachments = listOfNotNull(File(filesDir, "images"), File(filesDir, "attachments"),
            externalFiles?.let { File(it, Environment.DIRECTORY_MUSIC) }).flatMap { it.listFiles()?.filter { f -> f.isFile }.orEmpty() }
        val (usedAttachments, unusedAttachments) = attachments.partition { it.name in referenced }
        addCreated("created:unused_attachments", R.string.storage_item_attachments_unused, unusedAttachments, detail = R.string.storage_item_attachments_unused_desc)
        if (usedAttachments.isNotEmpty()) items += StorageItem("data:attachments", StorageGroup.APP_DATA, StorageKind.READ_ONLY,
            labelRes = R.string.storage_item_attachments_in_use, bytes = bytesOf(usedAttachments), files = usedAttachments)
        publish()

        // Caches: cache/ (LiteRT and XNNPack weight caches, TTS/ASR caches, OpenCL kernels, temporary audio and
        // images, model export ZIPs), the external cache, runtime libraries copied from the APK (QAIRT, LiteRT NPU
        // dispatch, llama.cpp Hexagon skels, Stable Diffusion's QNN libraries, Magenta's kernels), the media search
        // index, old memory files and debug output. Their owners copy or build them again when needed.
        val existingClaims = owners.values.flatten().map { it.path }
        val createdCache = (MUSIC_CACHE_DIRS + "inpaint" + "bg_removal").map { File(context.cacheDir, it).path }.toSet()
        val looseCacheFiles = mutableListOf<File>()
        context.cacheDir.listFiles()?.forEach { child ->
            if (child.path in createdCache || existingClaims.any { it == child.path || it.startsWith(child.path + "/") }) return@forEach
            if (!child.isDirectory) { looseCacheFiles += child; return@forEach }
            val bytes = size(child)
            if (bytes > 0L) items += StorageItem("cache:${child.path}", StorageGroup.CACHES, StorageKind.CACHE, name = child.name,
                location = "cache", bytes = bytes, files = listOf(child))
        }
        context.externalCacheDir?.listFiles()?.let { looseCacheFiles += it }
        fun addCache(key: String, @StringRes label: Int, files: List<File>) {
            val existing = files.filter { exists(it) }
            val bytes = bytesOf(existing)
            if (bytes > 0L) items += StorageItem(key, StorageGroup.CACHES, StorageKind.CACHE, labelRes = label, bytes = bytes, files = existing)
        }
        addCache("cache:temp", R.string.storage_item_temp_files, looseCacheFiles)
        addCache("cache:runtime", R.string.storage_item_runtime,
            filesDir.listFiles { f ->
                f.name.startsWith("litert_npu_qnn_") || f.name.startsWith("llama_htp_") ||
                    f.name in setOf("litertlm_npu", "runtime_libs", "magenta_rt2_run")
            }?.toList().orEmpty() + File(context.noBackupFilesDir, "litert_npu"))
        addCache("cache:media_index", R.string.storage_item_media_index, listOf(File(filesDir, "media_search")))
        addCache("cache:old_memory", R.string.storage_item_old_memory, listOf(File(filesDir, "memory_media")))
        addCache("cache:debug", R.string.storage_item_debug, listOf(File(filesDir, "debug_vae_vulkan"), File(filesDir, "debug_dump_latent")))

        // Everything the app has: its data folder (links skipped), models on the SD card, and Android/data/<package>.
        var total = sizeOf(context.dataDir)
        if (ModelStorage.isOnSdCard(context)) total += sizeOf(modelsDir.canonicalFile)
        externalFiles?.parentFile?.let { total += sizeOf(it) }
        val other = total - bytesOf(items.flatMap { it.files })
        if (other > 0L) items += StorageItem("data:other", StorageGroup.APP_DATA, StorageKind.READ_ONLY,
            labelRes = R.string.storage_item_other, bytes = other)

        return StorageScan(items.toList(), groupTotals(items, ::size), total.coerceAtLeast(0L), owners)
    }

    /** Group sizes, counting a file once even when two models share it. */
    private fun groupTotals(items: List<StorageItem>, size: (File) -> Long): Map<StorageGroup, Long> =
        items.groupBy { it.group }.mapValues { (_, groupItems) ->
            val withFiles = groupItems.filter { it.files.isNotEmpty() }
            uniqueTopLevel(withFiles.flatMap { it.files }).sumOf(size) + groupItems.filter { it.files.isEmpty() }.sumOf { it.bytes }
        }

    /** [files] without duplicates and without files inside another listed folder. */
    private fun uniqueTopLevel(files: List<File>): List<File> {
        val paths = files.map { it.path }.toSet()
        return files.distinctBy { it.path }.filter { file ->
            generateSequence(file.parentFile) { it.parentFile }.none { it.path in paths }
        }
    }

    /** True when another model ([owners] key other than [ownerKey]) uses [file], the same path or one inside it. */
    fun usedByOthers(scan: StorageScan, ownerKey: String, file: File): Boolean = scan.owners.any { (key, paths) ->
        key != ownerKey && paths.any { it.path == file.path || it.path.startsWith(file.path + "/") || file.path.startsWith(it.path + "/") }
    }

    /**
     * Deletes [file] (a folder with everything in it) without following links, so a link to a model folder removes
     * only the link. The app's own top folders, chats and settings are refused. False when something remains.
     */
    fun delete(context: Context, file: File): Boolean {
        val filesDir = context.filesDir
        val protectedRoots = (listOf(context.dataDir, filesDir, context.cacheDir, context.noBackupFilesDir, context.codeCacheDir,
            File(filesDir, "datastore"), File(context.dataDir, "shared_prefs"), File(context.dataDir, "databases"),
            context.getExternalFilesDir(null), context.externalCacheDir) + MODEL_ROOTS.map { File(filesDir, it) }).filterNotNull()
        if (protectedRoots.any { it.path == file.path }) return false
        val neverDelete = listOf(File(filesDir, "datastore"), File(context.dataDir, "shared_prefs"), File(context.dataDir, "databases"))
        if (neverDelete.any { file.path.startsWith(it.path + "/") }) return false
        deleteWithoutLinks(file)
        return !exists(file)
    }

    private fun deleteWithoutLinks(file: File) {
        if (!Files.isSymbolicLink(file.toPath()) && file.isDirectory) file.listFiles()?.forEach { deleteWithoutLinks(it) }
        file.delete()
    }
}
