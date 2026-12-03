package com.llmhub.llmhub.screens

import android.provider.OpenableColumns
import android.provider.DocumentsContract
import com.llmhub.llmhub.vibecode.CodexWorkspace
import android.app.Activity
import android.view.WindowManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.scrollBy
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.filled.Clear
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.GetApp
import androidx.compose.material.icons.filled.ModelTraining
import androidx.compose.material.icons.filled.OpenInBrowser
import androidx.compose.material.icons.filled.Save
import androidx.compose.material.icons.filled.Send
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Chat
import androidx.compose.material.icons.filled.Code
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.TextButton
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.platform.LocalSoftwareKeyboardController
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.layout.onSizeChanged
import androidx.lifecycle.viewmodel.compose.viewModel
import com.llmhub.llmhub.R
import com.llmhub.llmhub.components.FeatureModelSettingsSheet
import com.llmhub.llmhub.components.ThinkingAwareResultContent
import com.llmhub.llmhub.viewmodels.CodeLanguage
import com.llmhub.llmhub.viewmodels.VibeChatSessionSummary
import com.llmhub.llmhub.viewmodels.VibeCoderViewModel
import com.llmhub.llmhub.viewmodels.VibeChatMessage
import kotlinx.coroutines.delay

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun VibeCoderScreen(
    onNavigateBack: () -> Unit,
    onNavigateToModels: () -> Unit,
    onNavigateToCanvas: ((String, String) -> Unit)? = null,
    viewModel: VibeCoderViewModel = viewModel()
) {
    val context = LocalContext.current
    val view = LocalView.current
    val clipboardManager = LocalClipboardManager.current
    var showSettingsSheet by remember { mutableStateOf(false) }
    var chatInput by rememberSaveable { mutableStateOf("") }
    var chatPaneVisible by rememberSaveable { mutableStateOf(true) }
    var chatPaneRatio by rememberSaveable { mutableStateOf(0.36f) }
    var showNewFileDialog by remember { mutableStateOf(false) }
    var newFileNameInput by rememberSaveable { mutableStateOf("") }
    var pendingDeleteChatId by remember { mutableStateOf<String?>(null) }
    var pendingDeleteFile by remember { mutableStateOf<Pair<String, String>?>(null) }

    val availableModels by viewModel.availableModels.collectAsState()
    val selectedModel by viewModel.selectedModel.collectAsState()
    val selectedBackend by viewModel.selectedBackend.collectAsState()
    val selectedNpuDeviceId by viewModel.selectedNpuDeviceId.collectAsState()
    val selectedMaxTokens by viewModel.selectedMaxTokens.collectAsState()
    val isModelLoaded by viewModel.isModelLoaded.collectAsState()
    val isLoading by viewModel.isLoading.collectAsState()
    val isProcessing by viewModel.isProcessing.collectAsState()
    val codexEnabled by viewModel.codexEnabled.collectAsState()
    val claudeCodeEnabled by viewModel.claudeCodeEnabled.collectAsState()
    // Codex or Claude Code: an agent in Termux edits the project folder instead of the editor's in-app flow.
    val agentMode = codexEnabled || claudeCodeEnabled
    val workspaceRevision by viewModel.workspaceRevision.collectAsState()
    var installAfterPermission by remember { mutableStateOf(false) }
    var claudeAfterPermission by remember { mutableStateOf(false) }
    // Why Codex mode can't turn on, shown under its switch: the settings sheet covers the snackbar.
    var codexProblem by remember { mutableStateOf<String?>(null) }
    val termuxPermission = androidx.activity.compose.rememberLauncherForActivityResult(
        androidx.activity.result.contract.ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            codexProblem = null
            if (claudeAfterPermission) {
                viewModel.setClaudeCodeEnabled(true)
                if (installAfterPermission) viewModel.installClaudeCode()
            } else {
                viewModel.setCodexEnabled(true)
                if (installAfterPermission) viewModel.installCodex()
            }
        } else {
            codexProblem = "termux_permission_required"
            viewModel.setError(context.getString(R.string.agent_mcp_termux_permission_required))
        }
        installAfterPermission = false
    }
    fun enableAgent(claudeCode: Boolean, install: Boolean = false) {
        val problem = com.llmhub.llmhub.agent.termuxRunCommandProblem(context)
        codexProblem = problem
        if (problem != null) {
            viewModel.setError(context.getString(when (problem) {
                "termux_disabled" -> R.string.agent_mcp_termux_disabled
                "termux_not_installed" -> R.string.agent_mcp_termux_not_installed
                else -> R.string.agent_mcp_termux_run_command_unavailable
            }))
        } else if (androidx.core.content.ContextCompat.checkSelfPermission(context,
                com.llmhub.llmhub.agent.TERMUX_RUN_COMMAND_PERMISSION) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
            installAfterPermission = install
            claudeAfterPermission = claudeCode
            termuxPermission.launch(com.llmhub.llmhub.agent.TERMUX_RUN_COMMAND_PERMISSION)
        } else if (claudeCode) {
            viewModel.setClaudeCodeEnabled(true)
            if (install) viewModel.installClaudeCode()
        } else {
            viewModel.setCodexEnabled(true)
            if (install) viewModel.installCodex()
        }
    }
    val generatedCode by viewModel.generatedCode.collectAsState()
    val chatMessages by viewModel.chatMessages.collectAsState()
    val chatSessions by viewModel.chatSessions.collectAsState()
    val activeChatSessionId by viewModel.activeChatSessionId.collectAsState()
    val editCheckpoints by viewModel.editCheckpoints.collectAsState()
    val codeLanguage by viewModel.codeLanguage.collectAsState()
    val currentFileUri by viewModel.currentFileUri.collectAsState()
    val currentFileName by viewModel.currentFileName.collectAsState()
    val currentFolderUri by viewModel.currentFolderUri.collectAsState()
    val isDirty by viewModel.isDirty.collectAsState()
    val errorMessage by viewModel.errorMessage.collectAsState()
    val contextUsage by viewModel.contextUsageFraction.collectAsState()
    val contextLabel by viewModel.contextUsageLabel.collectAsState()

    DisposableEffect(view) {
        val window = (view.context as? Activity)?.window
        val originalSoftInputMode = window?.attributes?.softInputMode
        window?.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_NOTHING)
        onDispose {
            if (window != null && originalSoftInputMode != null) {
                window.setSoftInputMode(originalSoftInputMode)
            }
        }
    }

    val snackbarHostState = remember { SnackbarHostState() }
    var folderFiles by remember { mutableStateOf<List<Pair<String, String>>>(emptyList()) }
    var didAutoRestore by remember { mutableStateOf(false) }
    LaunchedEffect(errorMessage) {
        errorMessage?.let {
            snackbarHostState.showSnackbar(it)
            viewModel.clearError()
        }
    }

    val openFileLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            try {
                context.contentResolver.takePersistableUriPermission(
                    uri,
                    android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION or android.content.Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                )
            } catch (_: Exception) {}

            val content = runCatching {
                context.contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() } ?: ""
            }.getOrDefault("")

            val fileName = runCatching {
                context.contentResolver.query(uri, null, null, null, null)?.use { cursor ->
                    val nameIndex = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (cursor.moveToFirst() && nameIndex >= 0) cursor.getString(nameIndex) else null
                }
            }.getOrNull() ?: "untitled.txt"

            viewModel.openEditorFile(uri.toString(), fileName, content)
        }
    }

    val openFolderLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocumentTree()
    ) { treeUri ->
        if (treeUri != null) {
            try {
                context.contentResolver.takePersistableUriPermission(
                    treeUri,
                    android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION or android.content.Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                )
            } catch (_: Exception) {}
            viewModel.openFolder(treeUri.toString())
        }
    }

    fun saveToUri(uriString: String?, fileNameFallback: String = "untitled.txt") {
        if (uriString.isNullOrBlank()) {
            viewModel.setError(context.getString(R.string.vibe_coder_no_file_selected_error))
            return
        }
        val uri = android.net.Uri.parse(uriString)
        val success = runCatching {
            if (uri.scheme == "file" || uri.scheme.isNullOrEmpty()) {
                val f = java.io.File(uri.path ?: uriString)
                f.parentFile?.mkdirs()
                f.writeText(generatedCode)
                true
            } else {
                context.contentResolver.openOutputStream(uri, "wt")?.use { os ->
                    os.write(generatedCode.toByteArray())
                    os.flush()
                }
                true
            }
        }.isSuccess
        if (success) {
            viewModel.markSaved(uriString, currentFileName ?: fileNameFallback)
        }
    }

    fun loadFileFromUri(uriString: String) {
        val uri = android.net.Uri.parse(uriString)
        val content = runCatching {
            if (uri.scheme == "file" || uri.scheme.isNullOrEmpty()) {
                val f = java.io.File(uri.path ?: uriString)
                if (f.exists()) f.readText() else ""
            } else {
                context.contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() } ?: ""
            }
        }.getOrDefault("")
        val fileName = runCatching {
            if (uri.scheme == "file" || uri.scheme.isNullOrEmpty()) {
                java.io.File(uri.path ?: uriString).name
            } else {
                context.contentResolver.query(uri, null, null, null, null)?.use { cursor ->
                    val nameIndex = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (cursor.moveToFirst() && nameIndex >= 0) cursor.getString(nameIndex) else null
                }
            }
        }.getOrNull() ?: "untitled.txt"
        viewModel.openEditorFile(uriString, fileName, content)
    }

    fun refreshFolderFiles(folderUriString: String?): List<Pair<String, String>> {
        if (folderUriString.isNullOrBlank()) {
            folderFiles = emptyList()
            return emptyList()
        }

        fun isQualifiedCodeFile(name: String): Boolean {
            val n = name.lowercase()
            val supportedExts = listOf(
                "py", "js", "ts", "java", "kt", "cs", "cpp", "cc", "cxx", "c", "h",
                "go", "rs", "html", "htm", "css", "php", "rb", "swift", "dart",
                "lua", "sh", "bash", "zsh", "sql", "json", "md", "txt", "xml"
            )
            if (supportedExts.any { n.endsWith(".$it") }) return true
            return supportedExts.any { n.contains(".$it.") }
        }

        val treeUri = android.net.Uri.parse(folderUriString)
        val realPath = CodexWorkspace.resolveRealPath(context, treeUri)
        // A document-tree grant does not grant direct filesystem access on Android.
        // Keep document URIs for files opened through the folder picker.
        if (realPath != null && treeUri.scheme != "content") {
            val dir = java.io.File(realPath)
            if (dir.exists() && dir.isDirectory) {
                val files = mutableListOf<Pair<String, String>>()
                dir.walkTopDown().filter { it.isFile && isQualifiedCodeFile(it.name) }.forEach { file ->
                    val rel = file.relativeTo(dir).path
                    files.add(Pair(android.net.Uri.fromFile(file).toString(), rel))
                }
                files.sortBy { it.second.lowercase() }
                folderFiles = files
                return files
            }
        }

        val docId = runCatching { DocumentsContract.getTreeDocumentId(treeUri) }.getOrNull()
        if (docId == null) {
            folderFiles = emptyList()
            return emptyList()
        }
        val files = mutableListOf<Pair<String, String>>()
        val proj = arrayOf(
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE
        )

        fun scanFolder(folderDocId: String, pathPrefix: String) {
            val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, folderDocId)
            runCatching {
                context.contentResolver.query(childrenUri, proj, null, null, null)?.use { cursor ->
                    val idIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
                    val nameIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
                    val mimeIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_MIME_TYPE)
                    while (cursor.moveToNext()) {
                        if (idIdx < 0 || nameIdx < 0 || mimeIdx < 0) continue
                        val childDocId = cursor.getString(idIdx) ?: continue
                        val name = cursor.getString(nameIdx) ?: continue
                        val mime = cursor.getString(mimeIdx) ?: continue
                        if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
                            scanFolder(childDocId, "$pathPrefix$name/")
                            continue
                        }
                        if (!isQualifiedCodeFile(name)) continue
                        val childUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, childDocId)
                        files.add(Pair(childUri.toString(), "$pathPrefix$name"))
                    }
                }
            }
        }
        scanFolder(docId, "")
        files.sortBy { it.second.lowercase() }
        folderFiles = files
        return files
    }

    fun createFileInCurrentFolder(fileName: String) {
        val folder = currentFolderUri ?: return
        val treeUri = android.net.Uri.parse(folder)
        val treeDocId = runCatching { DocumentsContract.getTreeDocumentId(treeUri) }.getOrNull()
        val realPath = CodexWorkspace.resolveRealPath(context, treeUri)
        // Use the folder's document grant even when its physical path is known.
        // Scoped storage can deny File writes while DocumentsContract is authorized.
        if (treeDocId == null && realPath != null) {
            val dir = java.io.File(realPath)
            dir.mkdirs()
            val newFile = java.io.File(dir, fileName)
            val created = runCatching {
                if (!newFile.exists()) {
                    newFile.parentFile?.mkdirs()
                    check(newFile.createNewFile())
                }
                check(newFile.isFile)
            }.isSuccess
            if (!created) {
                viewModel.setError(context.getString(R.string.file_save_error))
                return
            }
            val newUri = android.net.Uri.fromFile(newFile).toString()
            loadFileFromUri(newUri)
            refreshFolderFiles(folder)
            return
        }

        if (treeDocId == null) return
        val parentDocUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, treeDocId)
        val mime = when {
            fileName.endsWith(".py", true) -> "text/x-python"
            fileName.endsWith(".js", true) -> "application/javascript"
            fileName.endsWith(".ts", true) -> "application/typescript"
            fileName.endsWith(".java", true) -> "text/x-java-source"
            fileName.endsWith(".kt", true) -> "text/x-kotlin"
            fileName.endsWith(".cs", true) -> "text/x-csharp"
            fileName.endsWith(".html", true) || fileName.endsWith(".htm", true) -> "text/html"
            fileName.endsWith(".css", true) -> "text/css"
            fileName.endsWith(".c", true) || fileName.endsWith(".h", true) ||
                fileName.endsWith(".cpp", true) || fileName.endsWith(".cc", true) || fileName.endsWith(".cxx", true) -> "text/x-c"
            fileName.endsWith(".go", true) -> "text/x-go"
            fileName.endsWith(".rs", true) -> "text/x-rustsrc"
            fileName.endsWith(".php", true) -> "application/x-httpd-php"
            fileName.endsWith(".rb", true) -> "text/x-ruby"
            fileName.endsWith(".swift", true) -> "text/x-swift"
            fileName.endsWith(".dart", true) -> "application/dart"
            fileName.endsWith(".lua", true) -> "text/x-lua"
            fileName.endsWith(".sh", true) || fileName.endsWith(".bash", true) || fileName.endsWith(".zsh", true) -> "application/x-sh"
            fileName.endsWith(".sql", true) -> "application/sql"
            else -> "text/plain"
        }
        val newUri = runCatching {
            DocumentsContract.createDocument(context.contentResolver, parentDocUri, mime, fileName)
        }.getOrNull()
        if (newUri == null) viewModel.setError(context.getString(R.string.file_save_error))
        if (newUri != null) {
            val actualName = runCatching {
                context.contentResolver.query(newUri, null, null, null, null)?.use { cursor ->
                    val nameIndex = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (cursor.moveToFirst() && nameIndex >= 0) cursor.getString(nameIndex) else null
                }
            }.getOrNull()
            val resolvedUri = if (!actualName.isNullOrBlank() && actualName != fileName) {
                runCatching {
                    DocumentsContract.renameDocument(context.contentResolver, newUri, fileName)
                }.getOrNull() ?: newUri
            } else {
                newUri
            }
            runCatching {
                context.contentResolver.openOutputStream(resolvedUri, "wt")?.use { os ->
                    os.write(ByteArray(0))
                    os.flush()
                }
            }
            loadFileFromUri(resolvedUri.toString())
            refreshFolderFiles(currentFolderUri)
        }
    }

    fun deleteFileByUri(uriString: String) {
        val uri = android.net.Uri.parse(uriString)
        val ok = runCatching {
            if (uri.scheme == "file" || uri.scheme.isNullOrEmpty()) {
                val f = java.io.File(uri.path ?: uriString)
                f.delete()
            } else {
                DocumentsContract.deleteDocument(context.contentResolver, uri)
            }
        }.getOrDefault(false)
        if (!ok) {
            viewModel.setError(context.getString(R.string.vibe_coder_delete_file_error))
            return
        }
        if (currentFileUri == uriString) {
            val files = refreshFolderFiles(currentFolderUri)
            val next = files.firstOrNull()?.first
            if (next != null) {
                loadFileFromUri(next)
            } else {
                viewModel.clearCurrentFileSession()
            }
        } else {
            refreshFolderFiles(currentFolderUri)
        }
    }

    LaunchedEffect(currentFolderUri, workspaceRevision) {
        val files = refreshFolderFiles(currentFolderUri)
        if (currentFileUri == null && currentFileName == null && files.isNotEmpty()) {
            loadFileFromUri(files.first().first)
        }
    }

    LaunchedEffect(currentFileUri, currentFolderUri, generatedCode, isDirty) {
        if (didAutoRestore) return@LaunchedEffect
        didAutoRestore = true
        when {
            !currentFileUri.isNullOrBlank() -> {
                val hasUnsavedDraft = isDirty || generatedCode.isNotBlank()
                if (!hasUnsavedDraft) loadFileFromUri(currentFileUri!!)
            }
            !currentFolderUri.isNullOrBlank() -> refreshFolderFiles(currentFolderUri)
        }
    }

    LaunchedEffect(generatedCode, isDirty, currentFileUri, currentFileName, isProcessing) {
        if (agentMode && isProcessing) return@LaunchedEffect
        if (!isDirty) return@LaunchedEffect
        val uri = currentFileUri ?: return@LaunchedEffect
        delay(500)
        val success = runCatching {
            context.contentResolver.openOutputStream(android.net.Uri.parse(uri), "wt")?.use { os ->
                os.write(generatedCode.toByteArray())
                os.flush()
            }
        }.isSuccess
        if (success) {
            viewModel.markSaved(uri, currentFileName ?: "untitled.txt")
        } else {
            viewModel.setError(context.getString(R.string.vibe_coder_autosave_failed))
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(stringResource(R.string.vibe_coder_title)) },
                navigationIcon = {
                    IconButton(onClick = {
                        viewModel.stopAndUnloadOnExit()
                        onNavigateBack()
                    }) {
                        Icon(Icons.Default.ArrowBack, contentDescription = stringResource(R.string.back))
                    }
                },
                actions = {
                    IconButton(onClick = { showSettingsSheet = true }) {
                        Icon(Icons.Default.Tune, contentDescription = stringResource(R.string.feature_settings_title))
                    }
                }
            )
        },
        snackbarHost = { SnackbarHost(snackbarHostState) }
    ) { innerPadding ->
        if (selectedModel == null) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .verticalScroll(rememberScrollState())
                    .padding(innerPadding)
                    .padding(32.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Icon(
                    imageVector = Icons.Default.ModelTraining,
                    contentDescription = null,
                    modifier = Modifier.size(80.dp),
                    tint = MaterialTheme.colorScheme.primary
                )
                Spacer(modifier = Modifier.height(24.dp))
                Text(
                    text = stringResource(
                        if (availableModels.isEmpty()) R.string.download_models_first
                        else R.string.scam_detector_load_model
                    ),
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold,
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(12.dp))
                Text(
                    text = stringResource(R.string.scam_detector_load_model_desc),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(32.dp))
                FilledTonalButton(
                    onClick = {
                        if (availableModels.isEmpty()) onNavigateToModels()
                        else showSettingsSheet = true
                    },
                    modifier = Modifier.fillMaxWidth(0.7f)
                ) {
                    Icon(
                        imageVector = if (availableModels.isEmpty()) Icons.Default.GetApp else Icons.Default.Tune,
                        contentDescription = null
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        stringResource(
                            if (availableModels.isEmpty()) R.string.download_models
                            else R.string.feature_settings_title
                        )
                    )
                }
            }
        } else if (currentFolderUri.isNullOrBlank()) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
                    .padding(24.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Icon(Icons.Default.FolderOpen, contentDescription = null, modifier = Modifier.size(72.dp))
                Spacer(modifier = Modifier.height(14.dp))
                Text(
                    text = stringResource(R.string.vibe_coder_select_folder_title),
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold
                )
                Spacer(modifier = Modifier.height(10.dp))
                Text(
                    text = stringResource(R.string.vibe_coder_select_folder_desc),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    textAlign = TextAlign.Center
                )
                Spacer(modifier = Modifier.height(16.dp))
                Button(onClick = { openFolderLauncher.launch(null) }) {
                    Icon(Icons.Default.FolderOpen, contentDescription = null)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(stringResource(R.string.vibe_coder_open_folder))
                }
            }
        } else {
            BoxWithConstraints(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
                    .padding(12.dp)
            ) {
                val configuration = LocalConfiguration.current
                val isLandscape = configuration.orientation == android.content.res.Configuration.ORIENTATION_LANDSCAPE
                val isWideLayout = maxWidth >= 840.dp || (isLandscape && maxWidth >= 700.dp)

                if (isWideLayout) {
                    var wideRowWidthPx by remember { mutableStateOf(1) }
                    Column(modifier = Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Row(
                            modifier = Modifier
                                .fillMaxSize()
                                .onSizeChanged { wideRowWidthPx = it.width.coerceAtLeast(1) },
                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            EditorPane(
                                modifier = Modifier.weight(if (chatPaneVisible) 1f - chatPaneRatio else 1f),
                                code = generatedCode,
                                onCodeChange = { viewModel.updateGeneratedCode(it) },
                                isProcessing = isProcessing,
                                codeLanguage = codeLanguage,
                                canDiscardLastAiEdit = !agentMode && editCheckpoints.isNotEmpty(),
                                onDiscardLastAiEdit = { viewModel.revertLastCheckpoint() },
                                currentFileName = currentFileName,
                                hasFileSession = currentFileName != null,
                                isDirty = isDirty,
                                onOpenFile = {},
                                onOpenFolder = { openFolderLauncher.launch(null) },
                                folderFiles = folderFiles,
                                currentFileUri = currentFileUri,
                                onSelectFolderFile = { uri -> loadFileFromUri(uri) },
                                onDeleteFolderFile = { uri, name -> pendingDeleteFile = uri to name },
                                onNewFile = {
                                    showNewFileDialog = true
                                },
                                onSaveFile = { saveToUri(currentFileUri, currentFileName ?: "untitled.py") },
                                onCopy = { clipboardManager.setText(AnnotatedString(generatedCode)) },
                                onPreview = {
                                    onNavigateToCanvas?.invoke(generatedCode, "html")
                                },
                                canPreview = generatedCode.isNotBlank() && codeLanguage == CodeLanguage.HTML
                            )
                            if (chatPaneVisible) {
                                Box(
                                    modifier = Modifier
                                        .fillMaxHeight()
                                        .width(10.dp)
                                        .background(MaterialTheme.colorScheme.outline.copy(alpha = 0.35f), RoundedCornerShape(8.dp))
                                        .pointerInput(wideRowWidthPx) {
                                            detectDragGestures { change, dragAmount ->
                                                change.consume()
                                                val deltaRatio = dragAmount.x / wideRowWidthPx.toFloat()
                                                chatPaneRatio = (chatPaneRatio - deltaRatio).coerceIn(0.20f, 0.60f)
                                            }
                                        }
                                )
                                ChatPane(
                                    modifier = Modifier.weight(chatPaneRatio),
                                    messages = chatMessages,
                                    chatSessions = chatSessions,
                                    activeChatSessionId = activeChatSessionId,
                                    input = chatInput,
                                    onInputChange = { chatInput = it },
                                    isProcessing = isProcessing,
                                    hasFileSession = agentMode || currentFileName != null,
                                    contextUsage = contextUsage,
                                    contextLabel = contextLabel,
                                    showContextPercent = !agentMode,
                                    allowPromptEditing = !agentMode,
                                    showHideButton = true,
                                    onHidePanel = { chatPaneVisible = false },
                                    onNewChat = { viewModel.createNewChatSession() },
                                    onSelectChat = { viewModel.selectChatSession(it) },
                                    onDeleteChat = { pendingDeleteChatId = it },
                                    onEditPrompt = { id, text -> viewModel.editAndResendFromPrompt(id, text) },
                                    onStopGeneration = { viewModel.cancelGeneration() },
                                    onSend = {
                                        val p = chatInput.trim()
                                        if (p.isNotEmpty() && (agentMode || currentFileName != null)) {
                                            chatInput = ""
                                            viewModel.generateCode(p)
                                        }
                                    },
                                    onClearChat = { viewModel.clearChatSession() }
                                )
                            } else {
                                IconButton(onClick = { chatPaneVisible = true }) {
                                    Icon(Icons.Default.Chat, contentDescription = stringResource(R.string.vibe_coder_show_chat))
                                }
                            }
                        }
                    }
                } else {
                    Column(
                        modifier = Modifier
                            .fillMaxSize(),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        ChatPane(
                            modifier = Modifier.weight(0.45f),
                            messages = chatMessages,
                            chatSessions = chatSessions,
                            activeChatSessionId = activeChatSessionId,
                            input = chatInput,
                            onInputChange = { chatInput = it },
                            isProcessing = isProcessing,
                            hasFileSession = agentMode || currentFileName != null,
                            contextUsage = contextUsage,
                            contextLabel = contextLabel,
                            showContextPercent = !agentMode,
                            allowPromptEditing = !agentMode,
                            showHideButton = false,
                            onHidePanel = null,
                            onNewChat = { viewModel.createNewChatSession() },
                            onSelectChat = { viewModel.selectChatSession(it) },
                            onDeleteChat = { pendingDeleteChatId = it },
                            onEditPrompt = { id, text -> viewModel.editAndResendFromPrompt(id, text) },
                            onStopGeneration = { viewModel.cancelGeneration() },
                            onSend = {
                                val p = chatInput.trim()
                                if (p.isNotEmpty() && (agentMode || currentFileName != null)) {
                                    chatInput = ""
                                    viewModel.generateCode(p)
                                }
                            },
                            onClearChat = { viewModel.clearChatSession() }
                        )
                        EditorPane(
                            modifier = Modifier.weight(0.55f),
                            code = generatedCode,
                            onCodeChange = { viewModel.updateGeneratedCode(it) },
                            isProcessing = isProcessing,
                            codeLanguage = codeLanguage,
                            canDiscardLastAiEdit = !agentMode && editCheckpoints.isNotEmpty(),
                            onDiscardLastAiEdit = { viewModel.revertLastCheckpoint() },
                            currentFileName = currentFileName,
                            hasFileSession = currentFileName != null,
                            isDirty = isDirty,
                            onOpenFile = {},
                            onOpenFolder = { openFolderLauncher.launch(null) },
                            folderFiles = folderFiles,
                            currentFileUri = currentFileUri,
                            onSelectFolderFile = { uri -> loadFileFromUri(uri) },
                            onDeleteFolderFile = { uri, name -> pendingDeleteFile = uri to name },
                            onNewFile = {
                                showNewFileDialog = true
                            },
                            onSaveFile = { saveToUri(currentFileUri, currentFileName ?: "untitled.py") },
                            onCopy = { clipboardManager.setText(AnnotatedString(generatedCode)) },
                            onPreview = {
                                onNavigateToCanvas?.invoke(generatedCode, "html")
                            },
                            canPreview = generatedCode.isNotBlank() && codeLanguage == CodeLanguage.HTML
                        )
                    }
                }
            }
        }
    }

    if (showSettingsSheet) {
        FeatureModelSettingsSheet(
            availableModels = availableModels,
            initialSelectedModel = selectedModel,
            initialSelectedBackend = selectedBackend,
            initialSelectedNpuDeviceId = selectedNpuDeviceId,
            initialMaxTokens = selectedMaxTokens,
            currentlyLoadedModel = if (isModelLoaded) selectedModel else null,
            isLoadingModel = isLoading,
            onModelSelected = { if (!isProcessing) viewModel.selectModel(it) },
            onBackendSelected = { backend, deviceId -> if (!isProcessing) viewModel.selectBackend(backend, deviceId) },
            onMaxTokensChanged = { if (!isProcessing) viewModel.setMaxTokens(it) },
            onLoadModel = { model, maxTokens, backend, deviceId, nGpuLayers, isThinkingEnabled ->
                if (!isProcessing) {
                    viewModel.selectModel(model)
                    viewModel.setMaxTokens(maxTokens)
                    if (backend != null) viewModel.selectBackend(backend, deviceId)
                    viewModel.setNGpuLayers(nGpuLayers)
                    viewModel.setEnableThinking(isThinkingEnabled)
                    viewModel.loadModel()
                }
            },
            lfm3Thinking = viewModel::lfm3Thinking,
            configScope = com.llmhub.llmhub.data.ConfigScope.VIBE_CODER,
            maxTokensForModel = viewModel::savedMaxTokens,
            onUnloadModel = { viewModel.unloadModel() },
            onDismiss = { showSettingsSheet = false },
            extraModelConfigsContent = {
                Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(R.string.vibe_codex_mode), modifier = Modifier.weight(1f))
                    Switch(checked = codexEnabled, enabled = !isProcessing,
                        onCheckedChange = { if (it) enableAgent(claudeCode = false) else viewModel.setCodexEnabled(false) })
                }
                Row(modifier = Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(R.string.vibe_claude_code_mode), modifier = Modifier.weight(1f))
                    Switch(checked = claudeCodeEnabled, enabled = !isProcessing,
                        onCheckedChange = { if (it) enableAgent(claudeCode = true) else viewModel.setClaudeCodeEnabled(false) })
                }
                codexProblem?.takeIf { !agentMode }?.let { problem ->
                    Text(stringResource(when (problem) {
                        "termux_disabled" -> R.string.agent_mcp_termux_disabled
                        "termux_not_installed" -> R.string.agent_mcp_termux_not_installed
                        "termux_permission_required" -> R.string.agent_mcp_termux_permission_required
                        else -> R.string.agent_mcp_termux_run_command_unavailable
                    }), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                    if (problem == "termux_disabled") {
                        TextButton(onClick = { runCatching { context.startActivity(com.llmhub.llmhub.agent.termuxAppInfoIntent()) } }) {
                            Text(stringResource(R.string.gguf_engine_open_settings))
                        }
                    }
                }
                if (agentMode) {
                    Text(stringResource(R.string.vibe_codex_description),
                        style = MaterialTheme.typography.bodySmall)
                    Text(stringResource(R.string.agent_termux_guide_desc), style = MaterialTheme.typography.bodySmall)
                    androidx.compose.foundation.text.selection.SelectionContainer {
                        Text("mkdir -p ~/.termux && echo \"allow-external-apps = true\" >> ~/.termux/termux.properties",
                            style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace))
                    }
                    Text(stringResource(if (claudeCodeEnabled) R.string.vibe_claude_code_install_help else R.string.vibe_codex_install_help),
                        style = MaterialTheme.typography.bodySmall)
                    OutlinedButton(onClick = { enableAgent(claudeCode = claudeCodeEnabled, install = true) }, enabled = !isProcessing) {
                        Text(stringResource(if (claudeCodeEnabled) R.string.vibe_claude_code_install else R.string.vibe_codex_install))
                    }
                }
            }
        )
    }

    if (showNewFileDialog) {
        AlertDialog(
            onDismissRequest = { showNewFileDialog = false },
            title = { Text(stringResource(R.string.vibe_coder_create_file_title)) },
            text = {
                OutlinedTextField(
                    value = newFileNameInput,
                    onValueChange = { newFileNameInput = it },
                    singleLine = true,
                    placeholder = { Text(stringResource(R.string.vibe_coder_file_name_placeholder)) },
                    label = { Text(stringResource(R.string.vibe_coder_file_name_label)) }
                )
            },
            confirmButton = {
                Button(onClick = {
                    val name = newFileNameInput.trim()
                    if (name.isBlank() || !name.contains(".")) {
                        viewModel.setError(context.getString(R.string.vibe_coder_file_name_error))
                        return@Button
                    }
                    createFileInCurrentFolder(name)
                    newFileNameInput = ""
                    showNewFileDialog = false
                }) {
                    Text(stringResource(R.string.vibe_coder_create))
                }
            },
            dismissButton = {
                Button(onClick = {
                    showNewFileDialog = false
                    newFileNameInput = ""
                }) {
                    Text(stringResource(R.string.cancel))
                }
            }
        )
    }

    if (pendingDeleteChatId != null) {
        AlertDialog(
            onDismissRequest = { pendingDeleteChatId = null },
            title = { Text(stringResource(R.string.vibe_coder_delete_chat_title)) },
            text = { Text(stringResource(R.string.vibe_coder_delete_chat_message)) },
            confirmButton = {
                Button(onClick = {
                    pendingDeleteChatId?.let { viewModel.deleteChatSession(it) }
                    pendingDeleteChatId = null
                }) { Text(stringResource(R.string.delete)) }
            },
            dismissButton = {
                Button(onClick = { pendingDeleteChatId = null }) { Text(stringResource(R.string.cancel)) }
            }
        )
    }

    if (pendingDeleteFile != null) {
        val (uri, name) = pendingDeleteFile!!
        AlertDialog(
            onDismissRequest = { pendingDeleteFile = null },
            title = { Text(stringResource(R.string.vibe_coder_delete_file_title)) },
            text = { Text(stringResource(R.string.vibe_coder_delete_file_message, name)) },
            confirmButton = {
                Button(onClick = {
                    deleteFileByUri(uri)
                    pendingDeleteFile = null
                }) { Text(stringResource(R.string.delete)) }
            },
            dismissButton = {
                Button(onClick = { pendingDeleteFile = null }) { Text(stringResource(R.string.cancel)) }
            }
        )
    }

}

@Composable
private fun ChatPane(
    modifier: Modifier,
    messages: List<VibeChatMessage>,
    chatSessions: List<VibeChatSessionSummary>,
    activeChatSessionId: String?,
    input: String,
    onInputChange: (String) -> Unit,
    isProcessing: Boolean,
    hasFileSession: Boolean,
    contextUsage: Float,
    contextLabel: String,
    showContextPercent: Boolean,
    allowPromptEditing: Boolean,
    showHideButton: Boolean,
    onHidePanel: (() -> Unit)?,
    onNewChat: () -> Unit,
    onSelectChat: (String) -> Unit,
    onDeleteChat: (String) -> Unit,
    onEditPrompt: (String, String) -> Unit,
    onStopGeneration: () -> Unit,
    onSend: () -> Unit,
    onClearChat: () -> Unit
) {
    val chatListState = rememberLazyListState()
    var editingPromptId by remember { mutableStateOf<String?>(null) }
    var editingPromptText by rememberSaveable { mutableStateOf("") }
    val keyboardController = LocalSoftwareKeyboardController.current
    val focusManager = LocalFocusManager.current

    val onSendClick = {
        keyboardController?.hide()
        focusManager.clearFocus()
        if (isProcessing) onStopGeneration() else onSend()
    }

    LaunchedEffect(messages.size) {
        if (messages.isNotEmpty()) {
            chatListState.scrollToItem(messages.lastIndex)
            chatListState.scrollBy(100000f)
        }
    }

    LaunchedEffect(messages.lastOrNull()?.text) {
        if (messages.isNotEmpty()) {
            chatListState.scrollToItem(messages.lastIndex)
            chatListState.scrollBy(100000f)
        }
    }

    Card(
        modifier = modifier.fillMaxSize(),
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f))
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(12.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = stringResource(R.string.vibe_coder_ai_chat),
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold
                )
                Spacer(modifier = Modifier.weight(1f))
                Box(contentAlignment = Alignment.Center, modifier = Modifier.size(28.dp)) {
                    CircularProgressIndicator(
                        progress = contextUsage,
                        modifier = Modifier.size(24.dp),
                        strokeWidth = 2.dp
                    )
                    if (showContextPercent) {
                        Text(
                            text = if (contextUsage < 0.995f) contextLabel else "!",
                            style = MaterialTheme.typography.labelSmall
                        )
                    }
                }
                Spacer(modifier = Modifier.width(6.dp))
                if (showHideButton && onHidePanel != null) {
                    IconButton(onClick = onHidePanel) {
                        Icon(Icons.Default.Code, contentDescription = stringResource(R.string.vibe_coder_hide_chat))
                    }
                }
                IconButton(onClick = onClearChat, enabled = messages.isNotEmpty() && !isProcessing) {
                    Icon(Icons.Default.Clear, contentDescription = stringResource(R.string.vibe_coder_clear_chat))
                }
            }
            Spacer(modifier = Modifier.height(8.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                IconButton(onClick = onNewChat, enabled = !isProcessing) {
                    Icon(Icons.Default.Add, contentDescription = stringResource(R.string.vibe_coder_new_chat))
                }
                LazyRow(
                    modifier = Modifier.weight(1f),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    items(chatSessions) { s ->
                        val selected = s.id == activeChatSessionId
                        val chipContainerColor = if (selected) {
                            MaterialTheme.colorScheme.primaryContainer
                        } else {
                            MaterialTheme.colorScheme.secondaryContainer
                        }
                        val chipContentColor = if (selected) {
                            MaterialTheme.colorScheme.onPrimaryContainer
                        } else {
                            MaterialTheme.colorScheme.onSecondaryContainer
                        }
                        Surface(
                            shape = RoundedCornerShape(16.dp),
                            color = chipContainerColor
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Button(
                                    onClick = { onSelectChat(s.id) },
                                    modifier = Modifier.height(30.dp),
                                    shape = RoundedCornerShape(16.dp),
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = chipContainerColor,
                                        contentColor = chipContentColor
                                    )
                                ) {
                                    Text(
                                        s.title,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = chipContentColor
                                    )
                                }
                                IconButton(
                                    onClick = { onDeleteChat(s.id) },
                                    modifier = Modifier.size(24.dp)
                                ) {
                                    Icon(
                                        Icons.Default.Close,
                                        contentDescription = stringResource(R.string.vibe_coder_delete_chat_cd),
                                        modifier = Modifier.size(14.dp),
                                        tint = chipContentColor
                                    )
                                }
                            }
                        }
                    }
                }
            }
            Spacer(modifier = Modifier.height(8.dp))
            LazyColumn(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
                state = chatListState,
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(messages, key = { it.id }) { msg ->
                    val isUser = msg.role == "user"
                    Surface(
                        shape = RoundedCornerShape(10.dp),
                        color = if (isUser) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.secondaryContainer,
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(modifier = Modifier.padding(10.dp)) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text(
                                    text = when (msg.role) {
                                        "user" -> stringResource(R.string.vibe_coder_message_you)
                                        "terminal" -> stringResource(R.string.vibe_codex_terminal)
                                        else -> stringResource(R.string.vibe_coder_message_ai)
                                    },
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                                Spacer(modifier = Modifier.weight(1f))
                                msg.activityState?.let { state ->
                                    if (state == "running") {
                                        CircularProgressIndicator(modifier = Modifier.size(12.dp), strokeWidth = 2.dp)
                                        Spacer(modifier = Modifier.width(6.dp))
                                    }
                                    Text(stringResource(when (state) {
                                        "running" -> R.string.vibe_codex_running
                                        "failed" -> R.string.agent_tool_failed
                                        "stopped" -> R.string.vibe_codex_stopped
                                        else -> R.string.agent_tool_success
                                    }), style = MaterialTheme.typography.labelSmall)
                                }
                                if (isUser && allowPromptEditing) {
                                    IconButton(
                                        onClick = {
                                            editingPromptId = msg.id
                                            editingPromptText = msg.text
                                        },
                                        modifier = Modifier.size(20.dp)
                                    ) {
                                        Icon(Icons.Default.Edit, contentDescription = stringResource(R.string.vibe_coder_edit_resend_prompt), modifier = Modifier.size(14.dp))
                                    }
                                }
                            }
                            Spacer(modifier = Modifier.height(4.dp))
                            if (isUser && editingPromptId == msg.id) {
                                OutlinedTextField(
                                    value = editingPromptText,
                                    onValueChange = { editingPromptText = it },
                                    modifier = Modifier.fillMaxWidth(),
                                    maxLines = 5,
                                    singleLine = false
                                )
                                Spacer(modifier = Modifier.height(6.dp))
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                                ) {
                                    Button(
                                        onClick = {
                                            editingPromptId = null
                                            editingPromptText = ""
                                        },
                                        modifier = Modifier.weight(1f),
                                        colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.secondary)
                                    ) { Text(stringResource(R.string.cancel)) }
                                    Button(
                                        onClick = {
                                            onEditPrompt(msg.id, editingPromptText)
                                            editingPromptId = null
                                            editingPromptText = ""
                                        },
                                        enabled = editingPromptText.isNotBlank() && !isProcessing,
                                        modifier = Modifier.weight(1f)
                                    ) { Text(stringResource(R.string.vibe_coder_resend)) }
                                }
                            } else if (msg.role == "terminal") {
                                VibeTerminalOutput(msg.text)
                            } else if (isUser || msg.role == "status") {
                                Text(text = msg.text, style = MaterialTheme.typography.bodyMedium)
                            } else {
                                ThinkingAwareResultContent(
                                    content = msg.text,
                                    modifier = Modifier.fillMaxWidth(),
                                    useMarkdownForAnswer = true
                                )
                            }
                        }
                    }
                }
            }
            Spacer(modifier = Modifier.height(8.dp))
            OutlinedTextField(
                value = input,
                onValueChange = { if (!isProcessing) onInputChange(it) },
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(min = 56.dp),
                textStyle = TextStyle(color = MaterialTheme.colorScheme.onSurface),
                colors = OutlinedTextFieldDefaults.colors(
                    focusedTextColor = MaterialTheme.colorScheme.onSurface,
                    unfocusedTextColor = MaterialTheme.colorScheme.onSurface,
                    disabledTextColor = MaterialTheme.colorScheme.onSurfaceVariant,
                    focusedContainerColor = MaterialTheme.colorScheme.surface,
                    unfocusedContainerColor = MaterialTheme.colorScheme.surface,
                    disabledContainerColor = MaterialTheme.colorScheme.surface,
                    focusedBorderColor = MaterialTheme.colorScheme.primary,
                    unfocusedBorderColor = MaterialTheme.colorScheme.outline,
                    focusedPlaceholderColor = MaterialTheme.colorScheme.onSurfaceVariant,
                    unfocusedPlaceholderColor = MaterialTheme.colorScheme.onSurfaceVariant,
                    cursorColor = MaterialTheme.colorScheme.primary
                ),
                placeholder = {
                    Text(
                        if (hasFileSession) stringResource(R.string.vibe_coder_ask_ai_edit)
                        else stringResource(R.string.vibe_coder_create_open_file_hint)
                    )
                },
                maxLines = 5,
                enabled = hasFileSession,
                 keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                 keyboardActions = KeyboardActions(onSend = { onSendClick() }),
                 trailingIcon = {
                     IconButton(
                         onClick = { onSendClick() },
                         enabled = if (isProcessing) true else (input.isNotBlank() && hasFileSession)
                     ) {
                         if (isProcessing) {
                             Icon(Icons.Default.Close, contentDescription = stringResource(R.string.vibe_coder_stop_generation))
                         } else {
                             Icon(Icons.Default.Send, contentDescription = stringResource(R.string.send))
                         }
                     }
                 }
            )
        }
    }
}

@Composable
private fun VibeTerminalOutput(text: String) {
    val scroll = rememberScrollState()
    LaunchedEffect(text) {
        if (!scroll.isScrollInProgress) scroll.scrollTo(scroll.maxValue)
    }
    androidx.compose.foundation.text.selection.SelectionContainer {
        Text(text = text, style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
            modifier = Modifier.fillMaxWidth().heightIn(max = 260.dp).verticalScroll(scroll))
    }
}

@Composable
private fun EditorPane(
    modifier: Modifier,
    code: String,
    onCodeChange: (String) -> Unit,
    isProcessing: Boolean,
    codeLanguage: CodeLanguage,
    canDiscardLastAiEdit: Boolean,
    onDiscardLastAiEdit: () -> Unit,
    currentFileName: String?,
    hasFileSession: Boolean,
    isDirty: Boolean,
    onOpenFile: () -> Unit,
    onOpenFolder: () -> Unit,
    folderFiles: List<Pair<String, String>>,
    currentFileUri: String?,
    onSelectFolderFile: (String) -> Unit,
    onDeleteFolderFile: (String, String) -> Unit,
    onNewFile: () -> Unit,
    onSaveFile: () -> Unit,
    onCopy: () -> Unit,
    onPreview: () -> Unit,
    canPreview: Boolean
) {
    val scrollState = rememberScrollState()
    val shownCode = code
    Card(
        modifier = modifier.fillMaxSize(),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(12.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = currentFileName ?: stringResource(R.string.vibe_coder_code_editor),
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold
                )
                if (isDirty) {
                    Text(
                        text = " *",
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.primary
                    )
                }
                Spacer(modifier = Modifier.width(8.dp))
                if (codeLanguage != CodeLanguage.UNKNOWN) {
                    Surface(
                        shape = RoundedCornerShape(16.dp),
                        color = MaterialTheme.colorScheme.tertiary.copy(alpha = 0.2f)
                    ) {
                        Text(
                            text = codeLanguage.name,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.tertiary
                        )
                    }
                }
                Spacer(modifier = Modifier.weight(1f))
                IconButton(onClick = onOpenFolder, enabled = !isProcessing) {
                    Icon(Icons.Default.FolderOpen, contentDescription = stringResource(R.string.vibe_coder_open_folder))
                }
                IconButton(onClick = onNewFile, enabled = !isProcessing) {
                    Icon(Icons.Default.Add, contentDescription = stringResource(R.string.vibe_coder_new_file))
                }
                IconButton(onClick = onSaveFile, enabled = !isProcessing) {
                    Icon(Icons.Default.Save, contentDescription = stringResource(R.string.vibe_coder_save_file))
                }
                IconButton(onClick = onCopy, enabled = shownCode.isNotBlank()) {
                    Icon(Icons.Default.ContentCopy, contentDescription = stringResource(R.string.vibe_coder_copy_code))
                }
            }
            Spacer(modifier = Modifier.height(8.dp))
            val visibleFiles = folderFiles.toMutableList().apply {
                if (currentFileUri != null && currentFileName != null &&
                    none { it.first == currentFileUri || it.second == currentFileName }) {
                    add(currentFileUri to currentFileName)
                }
            }
            if (visibleFiles.isNotEmpty()) {
                LazyRow(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    items(visibleFiles) { item ->
                        val selected = item.first == currentFileUri || item.second == currentFileName
                        val chipContainerColor = if (selected) {
                            MaterialTheme.colorScheme.primaryContainer
                        } else {
                            MaterialTheme.colorScheme.secondaryContainer
                        }
                        val chipContentColor = if (selected) {
                            MaterialTheme.colorScheme.onPrimaryContainer
                        } else {
                            MaterialTheme.colorScheme.onSecondaryContainer
                        }
                        Surface(
                            shape = RoundedCornerShape(16.dp),
                            color = chipContainerColor
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Button(
                                    onClick = { onSelectFolderFile(item.first) },
                                    enabled = !isProcessing,
                                    modifier = Modifier.height(30.dp),
                                    shape = RoundedCornerShape(16.dp),
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = chipContainerColor,
                                        contentColor = chipContentColor,
                                        disabledContainerColor = chipContainerColor,
                                        disabledContentColor = chipContentColor
                                    )
                                ) {
                                    Text(
                                        item.second,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = chipContentColor
                                    )
                                }
                                IconButton(
                                    onClick = { onDeleteFolderFile(item.first, item.second) },
                                    enabled = !isProcessing,
                                    modifier = Modifier.size(24.dp)
                                ) {
                                    Icon(
                                        Icons.Default.Close,
                                        contentDescription = stringResource(R.string.vibe_coder_delete_file_cd),
                                        modifier = Modifier.size(14.dp),
                                        tint = chipContentColor
                                    )
                                }
                            }
                        }
                    }
                }
                Spacer(modifier = Modifier.height(8.dp))
            }
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .background(
                        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f),
                        shape = RoundedCornerShape(10.dp)
                    )
                    .verticalScroll(scrollState)
                    .padding(12.dp)
            ) {
                BasicTextField(
                    value = shownCode,
                    onValueChange = { if (hasFileSession && !isProcessing) onCodeChange(it) },
                    modifier = Modifier.fillMaxWidth(),
                    readOnly = !hasFileSession || isProcessing,
                    textStyle = MaterialTheme.typography.bodySmall.copy(
                        fontFamily = FontFamily.Monospace,
                        color = MaterialTheme.colorScheme.onSurface
                    ),
                    decorationBox = { innerTextField ->
                        if (shownCode.isBlank()) {
                            Text(
                                text = when {
                                    !hasFileSession -> stringResource(R.string.vibe_coder_open_or_create_file)
                                    isProcessing -> stringResource(R.string.vibe_coder_ai_editing)
                                    else -> stringResource(R.string.vibe_coder_write_code_hint)
                                },
                                style = MaterialTheme.typography.bodySmall.copy(
                                    fontFamily = FontFamily.Monospace,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                            )
                        }
                        innerTextField()
                    }
                )
            }
            Spacer(modifier = Modifier.height(8.dp))
            if (canDiscardLastAiEdit) {
                Button(
                    onClick = onDiscardLastAiEdit,
                    modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.secondary)
                ) {
                    Text(stringResource(R.string.vibe_coder_discard))
                }
                Spacer(modifier = Modifier.height(8.dp))
            }
            Button(
                onClick = onPreview,
                enabled = canPreview,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(44.dp),
                shape = RoundedCornerShape(50),
                colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.primary)
            ) {
                Icon(Icons.Default.OpenInBrowser, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(modifier = Modifier.width(8.dp))
                Text(stringResource(R.string.vibe_coder_preview))
            }
        }
    }
}
