package com.llmhub.llmhub.imagegen

import android.net.Uri
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.compose.ui.text.font.FontWeight
import com.llmhub.llmhub.R
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun imageExtraLabel(kind: String): String = when (kind) {
    "tags" -> stringResource(R.string.image_extras_tags)
    "definitions" -> stringResource(R.string.image_extras_definitions)
    else -> stringResource(R.string.image_extras_translations)
}

@Composable
fun ImageExtrasEditor(enabled: Boolean, onChanged: () -> Unit) {
    val context = LocalContext.current
    val store = remember { ImageExtrasStore(context) }
    var options by remember { mutableStateOf(store.load()) }
    fun save(value: ImageGenerationOptions) { options = value; store.save(value); onChanged() }
    val scope = rememberCoroutineScope()
    var addMenuOpen by remember { mutableStateOf(false) }
    var pendingKind by remember { mutableStateOf<String?>(null) }
    val invalidMessage = stringResource(R.string.image_extras_invalid)
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        val kind = pendingKind
        pendingKind = null
        if (uri == null || kind == null) return@rememberLauncherForActivityResult
        scope.launch {
            try {
                store.add(withContext(Dispatchers.IO) { store.importFile(uri, kind) })
                options = store.load()
                onChanged()
            } catch (e: Exception) {
                Toast.makeText(context, invalidMessage, Toast.LENGTH_LONG).show()
            }
        }
    }
    Card(
        shape = RoundedCornerShape(24.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
        modifier = Modifier.fillMaxWidth().padding(bottom = 16.dp)
    ) {
      Column(verticalArrangement = Arrangement.spacedBy(16.dp), modifier = Modifier.fillMaxWidth().padding(16.dp)) {
        Text(stringResource(R.string.image_extras_title), style = MaterialTheme.typography.titleMedium,
            fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
        OutlinedTextField(value = options.negativePrompt, onValueChange = { save(options.copy(negativePrompt = it)) },
            label = { Text(stringResource(R.string.image_extras_negative)) }, enabled = enabled, modifier = Modifier.fillMaxWidth(), shape = RoundedCornerShape(16.dp))
        Text("${stringResource(R.string.image_extras_guidance)}: ${"%.1f".format(options.guidance)}",
            style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
        Slider(value = options.guidance, onValueChange = { save(options.copy(guidance = it)) }, valueRange = 0f..20f, enabled = enabled)
        // Prompt lists are imported here, next to the model they feed.
        Box {
            OutlinedButton(onClick = { addMenuOpen = true }, enabled = enabled, modifier = Modifier.fillMaxWidth()) {
                Icon(Icons.Default.Add, contentDescription = null)
                Spacer(Modifier.width(8.dp))
                Text(stringResource(R.string.image_extras_add))
            }
            DropdownMenu(expanded = addMenuOpen, onDismissRequest = { addMenuOpen = false }) {
                ImageExtrasStore.kinds.forEach { kind ->
                    DropdownMenuItem(
                        text = { Text(imageExtraLabel(kind)) },
                        onClick = {
                            addMenuOpen = false
                            pendingKind = kind
                            picker.launch(arrayOf("*/*"))
                        }
                    )
                }
            }
        }
        Text(stringResource(R.string.image_extras_resource_hint), style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        options.assets.forEach { asset ->
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(asset.name)
                        Text(imageExtraLabel(asset.kind), style = MaterialTheme.typography.bodySmall)
                    }
                    Switch(checked = asset.enabled, onCheckedChange = { value ->
                        save(options.copy(assets = options.assets.map { if (it.id == asset.id) it.copy(enabled = value) else it }))
                    }, enabled = enabled)
                    IconButton(onClick = { save(options.copy(assets = options.assets.filterNot { it.id == asset.id })); store.remove(asset) }, enabled = enabled) {
                        Icon(Icons.Default.Delete, contentDescription = stringResource(R.string.delete))
                    }
                }
            }
        }
      }
    }
}

@Composable
fun ImagePromptResources(refresh: Int, prompt: String, onPromptChanged: (String) -> Unit) {
    val context = LocalContext.current
    val items = remember(refresh) { ImageExtrasStore(context).load().promptItems() }
    if (items.isNotEmpty()) LazyRow(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        items(items) { (name, value) -> AssistChip(onClick = { onPromptChanged(prompt + (if (prompt.isBlank()) "" else ", ") + value) }, label = { Text(name) }) }
    }
}
