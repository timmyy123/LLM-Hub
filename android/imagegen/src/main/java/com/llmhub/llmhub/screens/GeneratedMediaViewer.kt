package com.llmhub.llmhub.screens

import android.graphics.SurfaceTexture
import android.media.MediaPlayer
import android.text.format.DateUtils
import android.view.Surface
import android.view.TextureView
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.*
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.MusicNote
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.SaveAlt
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import coil.compose.AsyncImage
import com.llmhub.llmhub.R
import com.llmhub.llmhub.data.GeneratedMedia
import kotlinx.coroutines.delay
import java.io.File

/**
 * Full-screen viewer for a generated file from Settings > Storage: an audio player, a video player (MediaPlayer on a
 * TextureView, as Video Generator plays its result) or a zoomable image, with Share, Save to device and Delete.
 */
@Composable
fun GeneratedMediaViewer(
    media: GeneratedMedia.MediaFile,
    onDismiss: () -> Unit,
    onShare: () -> Unit,
    onSave: () -> Unit,
    onDelete: () -> Unit
) {
    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false)
    ) {
        Column(modifier = Modifier.fillMaxSize().background(Color.Black).systemBarsPadding()) {
            Row(modifier = Modifier.fillMaxWidth().padding(4.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = onDismiss) {
                    Icon(Icons.Default.Close, contentDescription = stringResource(R.string.close), tint = Color.White)
                }
                Text(
                    text = media.name,
                    color = Color.White,
                    style = MaterialTheme.typography.titleMedium,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f)
                )
            }
            Box(modifier = Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                when (media.type) {
                    GeneratedMedia.Type.IMAGE -> ZoomableImage(media.file)
                    GeneratedMedia.Type.VIDEO -> VideoPlayer(media.file)
                    GeneratedMedia.Type.AUDIO -> AudioPlayer(media.file)
                }
            }
            Row(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 8.dp),
                horizontalArrangement = Arrangement.SpaceEvenly
            ) {
                val white = ButtonDefaults.textButtonColors(contentColor = Color.White)
                TextButton(onClick = onShare, colors = white) {
                    Icon(Icons.Default.Share, contentDescription = null)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(stringResource(R.string.storage_media_share))
                }
                TextButton(onClick = onSave, colors = white) {
                    Icon(Icons.Default.SaveAlt, contentDescription = null)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(stringResource(R.string.storage_media_save))
                }
                TextButton(onClick = onDelete, colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error)) {
                    Icon(Icons.Outlined.Delete, contentDescription = null)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(stringResource(R.string.delete))
                }
            }
        }
    }
}

/** Pinch to zoom and pan, double tap to reset. Coil decodes off the main thread at screen size. */
@Composable
private fun ZoomableImage(file: File) {
    var scale by remember(file) { mutableFloatStateOf(1f) }
    var offsetX by remember(file) { mutableFloatStateOf(0f) }
    var offsetY by remember(file) { mutableFloatStateOf(0f) }
    AsyncImage(
        model = file,
        contentDescription = file.name,
        contentScale = ContentScale.Fit,
        modifier = Modifier
            .fillMaxSize()
            .pointerInput(file) {
                detectTapGestures(onDoubleTap = { scale = 1f; offsetX = 0f; offsetY = 0f })
            }
            .pointerInput(file) {
                detectTransformGestures { _, pan, zoom, _ ->
                    scale = (scale * zoom).coerceIn(1f, 8f)
                    val maxX = (size.width * (scale - 1)) / 2f
                    val maxY = (size.height * (scale - 1)) / 2f
                    offsetX = (offsetX + pan.x).coerceIn(-maxX, maxX)
                    offsetY = (offsetY + pan.y).coerceIn(-maxY, maxY)
                }
            }
            .graphicsLayer(scaleX = scale, scaleY = scale, translationX = offsetX, translationY = offsetY)
    )
}

/** A MediaPlayer for [file] that starts once prepared and is released when the viewer closes. */
private class Playback(val player: MediaPlayer) {
    var prepared by mutableStateOf(false)
    var playing by mutableStateOf(false)
    var failed by mutableStateOf(false)
    var positionMs by mutableLongStateOf(0L)
    var durationMs by mutableLongStateOf(0L)

    fun toggle() {
        if (!prepared) return
        runCatching {
            if (player.isPlaying) {
                player.pause()
                playing = false
            } else {
                if (durationMs > 0 && positionMs >= durationMs - 100) {
                    player.seekTo(0)
                    positionMs = 0
                }
                player.start()
                playing = true
            }
        }
    }

    fun seekTo(ms: Long) {
        if (!prepared) return
        positionMs = ms
        runCatching { player.seekTo(ms.toInt()) }
    }
}

@Composable
private fun rememberPlayback(file: File, onVideoSize: ((Int, Int) -> Unit)? = null): Playback {
    val playback = remember(file) { Playback(MediaPlayer()) }
    DisposableEffect(playback) {
        val player = playback.player
        runCatching {
            player.setDataSource(file.path)
            player.setOnPreparedListener {
                playback.durationMs = it.duration.toLong().coerceAtLeast(0L)
                playback.prepared = true
                it.start()
                playback.playing = true
            }
            player.setOnCompletionListener {
                playback.playing = false
                playback.positionMs = playback.durationMs
            }
            player.setOnVideoSizeChangedListener { _, w, h -> onVideoSize?.invoke(w, h) }
            player.setOnErrorListener { _, _, _ ->
                playback.failed = true
                playback.playing = false
                true
            }
            player.prepareAsync()
        }.onFailure { playback.failed = true }
        onDispose { player.release() }
    }
    LaunchedEffect(playback, playback.playing) {
        while (playback.playing) {
            runCatching { playback.positionMs = playback.player.currentPosition.toLong() }
            delay(200)
        }
    }
    return playback
}

@Composable
private fun PlaybackControls(playback: Playback) {
    var dragging by remember { mutableStateOf<Float?>(null) }
    val duration = playback.durationMs.coerceAtLeast(1L)
    Column(modifier = Modifier.fillMaxWidth().padding(horizontal = 24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Slider(
            value = dragging ?: (playback.positionMs.toFloat() / duration).coerceIn(0f, 1f),
            onValueChange = { dragging = it },
            onValueChangeFinished = {
                dragging?.let { playback.seekTo((it * duration).toLong()) }
                dragging = null
            },
            enabled = playback.prepared,
            colors = SliderDefaults.colors(thumbColor = Color.White, activeTrackColor = Color.White)
        )
        Row(modifier = Modifier.fillMaxWidth()) {
            val shown = dragging?.let { (it * duration).toLong() } ?: playback.positionMs
            Text(DateUtils.formatElapsedTime(shown / 1000), color = Color.White, style = MaterialTheme.typography.bodySmall)
            Spacer(modifier = Modifier.weight(1f))
            Text(DateUtils.formatElapsedTime(playback.durationMs / 1000), color = Color.White, style = MaterialTheme.typography.bodySmall)
        }
        FilledIconButton(onClick = playback::toggle, enabled = playback.prepared, modifier = Modifier.size(64.dp)) {
            Icon(
                imageVector = if (playback.playing) Icons.Default.Pause else Icons.Default.PlayArrow,
                contentDescription = stringResource(if (playback.playing) R.string.storage_media_pause else R.string.storage_media_play),
                modifier = Modifier.size(36.dp)
            )
        }
        if (playback.failed) {
            Text(stringResource(R.string.storage_media_open_failed), color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(top = 8.dp))
        }
    }
}

@Composable
private fun AudioPlayer(file: File) {
    val playback = rememberPlayback(file)
    Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(24.dp)) {
        Icon(Icons.Default.MusicNote, contentDescription = null, tint = Color.White, modifier = Modifier.size(96.dp))
        PlaybackControls(playback)
    }
}

/** TextureView, not VideoView, as in Video Generator: a SurfaceView sits outside the Compose layer. */
@Composable
internal fun VideoPlayer(file: File) {
    var textureView by remember(file) { mutableStateOf<TextureView?>(null) }
    val playback = rememberPlayback(file) { w, h -> textureView?.let { fitVideo(it, w, h) } }
    Column(modifier = Modifier.fillMaxSize(), horizontalAlignment = Alignment.CenterHorizontally) {
        AndroidView(
            factory = { ctx ->
                TextureView(ctx).apply {
                    textureView = this
                    surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                        override fun onSurfaceTextureAvailable(texture: SurfaceTexture, width: Int, height: Int) {
                            runCatching {
                                playback.player.setSurface(Surface(texture))
                                fitVideo(this@apply, playback.player.videoWidth, playback.player.videoHeight)
                            }
                        }
                        override fun onSurfaceTextureSizeChanged(texture: SurfaceTexture, width: Int, height: Int) {
                            runCatching { fitVideo(this@apply, playback.player.videoWidth, playback.player.videoHeight) }
                        }
                        override fun onSurfaceTextureDestroyed(texture: SurfaceTexture): Boolean {
                            runCatching { playback.player.setSurface(null) }
                            return true
                        }
                        override fun onSurfaceTextureUpdated(texture: SurfaceTexture) {}
                    }
                    setOnClickListener { playback.toggle() }
                }
            },
            modifier = Modifier.weight(1f).fillMaxWidth()
        )
        Spacer(modifier = Modifier.height(8.dp))
        PlaybackControls(playback)
    }
}

/** Letterboxes the video inside the TextureView (VideoView did this itself). Also used by GeneratedMediaViewer. */
internal fun fitVideo(view: TextureView, videoWidth: Int, videoHeight: Int) {
    if (videoWidth <= 0 || videoHeight <= 0 || view.width <= 0 || view.height <= 0) return
    val viewWidth = view.width.toFloat()
    val viewHeight = view.height.toFloat()
    val scale = minOf(viewWidth / videoWidth, viewHeight / videoHeight)
    val matrix = android.graphics.Matrix()
    matrix.setScale(videoWidth * scale / viewWidth, videoHeight * scale / viewHeight, viewWidth / 2, viewHeight / 2)
    view.setTransform(matrix)
}
