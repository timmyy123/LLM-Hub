package com.llmhub.llmhub.components

import android.graphics.RuntimeShader
import android.os.Build
import androidx.annotation.RequiresApi
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ShaderBrush
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.sin

/** What the voice orb shows. */
enum class VoiceOrbState { Idle, Listening, Thinking, Speaking, Paused }

/**
 * VibeVoice's orb: one seamless sphere of slowly flowing colour that swells with the voice level.
 *
 * Every frame only redraws the orb (time, level and state blend live in float states read in the draw
 * phase), so the screen around it never recomposes for the animation. [level] is read once per frame:
 * the microphone level while listening, the reply's playback level while speaking (negative when the
 * level is unknown, which gives a gentle speech-like motion instead).
 */
@Composable
fun VoiceOrb(
    state: VoiceOrbState,
    level: () -> Float,
    modifier: Modifier = Modifier,
) {
    val anim = remember { OrbAnimation() }
    val currentState by rememberUpdatedState(state)
    val currentLevel by rememberUpdatedState(level)

    LaunchedEffect(anim) {
        var last = 0L
        while (true) {
            withFrameNanos { now ->
                val dt = if (last == 0L) 0.016f else ((now - last) / 1e9f).coerceIn(0f, 0.1f)
                last = now
                anim.step(dt, currentState, currentLevel())
            }
        }
    }

    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
        ShaderOrb(anim, modifier)
    } else {
        CanvasOrb(anim, modifier)
    }
}

/** Animation state, advanced once per frame. Phases are integrated so speed changes never jump. */
private class OrbAnimation {
    val time = mutableFloatStateOf(0f)
    val flow = mutableFloatStateOf(0f)
    val swirl = mutableFloatStateOf(0f)
    val energy = mutableFloatStateOf(0f)
    // Blend weights of the five states; they always sum to 1.
    val weights = Array(5) { mutableFloatStateOf(if (it == 0) 1f else 0f) }

    private var smoothLevel = 0f

    fun step(dt: Float, state: VoiceOrbState, rawLevel: Float) {
        val t = time.floatValue + dt
        time.floatValue = if (t > 3600f) t - 3600f else t

        // Speech-like envelope when the reply's level is unknown (system TTS).
        val target = when {
            state == VoiceOrbState.Listening || state == VoiceOrbState.Speaking -> {
                if (rawLevel < 0f) {
                    val s = 0.5f + 0.5f * sin(t * 7.3f) * sin(t * 2.9f + 1.1f)
                    0.25f + 0.45f * s * s
                } else {
                    (rawLevel * 1.9f).coerceIn(0f, 1f).pow(0.8f)
                }
            }
            state == VoiceOrbState.Thinking -> 0.18f + 0.06f * sin(t * 2.1f)
            else -> 0f
        }
        // Fast attack, slower release: lively but never twitchy.
        val tau = if (target > smoothLevel) 0.07f else 0.28f
        smoothLevel += (target - smoothLevel) * (1f - exp(-dt / tau))
        energy.floatValue = smoothLevel

        // Cross-fade the state weights over about 0.45 s.
        val k = 1f - exp(-dt / 0.15f)
        var sum = 0f
        weights.forEachIndexed { i, w ->
            val goal = if (i == state.ordinal) 1f else 0f
            w.floatValue += (goal - w.floatValue) * k
            sum += w.floatValue
        }
        if (sum > 0f) weights.forEach { it.floatValue /= sum }

        val w = weights.map { it.floatValue }
        val speed = 0.22f * w[0] + 0.42f * w[1] + 0.55f * w[2] + 0.5f * w[3] + 0.08f * w[4] + smoothLevel * 0.9f
        flow.floatValue = (flow.floatValue + dt * speed) % 1000f
        val spin = 0.05f * w[0] + 0.08f * w[1] + 0.9f * w[2] + 0.12f * w[3]
        swirl.floatValue = ((swirl.floatValue + dt * spin) % (2f * PI.toFloat()))
    }

    /** Palette blended across the states: deep, mid, light and highlight colours. */
    fun palette(): Array<Color> {
        val out = arrayOf(Color.Black, Color.Black, Color.Black, Color.Black)
        for (c in 0 until 4) {
            var r = 0f; var g = 0f; var b = 0f
            for (s in 0 until 5) {
                val col = PALETTES[s][c]
                val w = weights[s].floatValue
                r += col.red * w; g += col.green * w; b += col.blue * w
            }
            out[c] = Color(r.coerceIn(0f, 1f), g.coerceIn(0f, 1f), b.coerceIn(0f, 1f))
        }
        return out
    }

    companion object {
        // Order: Idle, Listening, Thinking, Speaking, Paused.
        val PALETTES = arrayOf(
            arrayOf(Color(0xFF0B2A6F), Color(0xFF2F7BF6), Color(0xFF62CFFF), Color(0xFFF6EBDD)),
            arrayOf(Color(0xFF07408F), Color(0xFF1C8DFF), Color(0xFF63EDFF), Color(0xFFE6FFFC)),
            arrayOf(Color(0xFF22186E), Color(0xFF6656F5), Color(0xFF47B3FF), Color(0xFFF1E8FF)),
            arrayOf(Color(0xFF0D3A8A), Color(0xFF3F8CFF), Color(0xFF94D9FF), Color(0xFFFFE4C2)),
            arrayOf(Color(0xFF263140), Color(0xFF55667C), Color(0xFF8896AA), Color(0xFFC6CFDA)),
        )
    }
}

private const val ORB_SHADER = """
uniform float2 iResolution;
uniform float iTime;
uniform float iFlow;
uniform float iSwirl;
uniform float iEnergy;
uniform float iPause;
uniform half4 cDeep;
uniform half4 cMid;
uniform half4 cLight;
uniform half4 cGlow;

half4 main(float2 fragCoord) {
    float2 uv = (fragCoord - 0.5 * iResolution) / (0.5 * min(iResolution.x, iResolution.y));
    float d = length(uv);
    float ang = atan(uv.y, uv.x);
    float e = iEnergy;

    // Radius: a slow breath plus the voice level, with a soft low-frequency wobble of the outline.
    float R = 0.82 * (1.0 + 0.012 * sin(iTime * 1.05)) * (1.0 + 0.11 * e) * (1.0 - 0.05 * iPause);
    float wob = (0.006 + 0.03 * e) * (0.6 * sin(ang * 3.0 + iFlow * 2.3) + 0.4 * sin(ang * 2.0 - iFlow * 3.1 + 1.7));
    float edge = R * (1.0 + wob);
    float inside = 1.0 - smoothstep(edge - 0.010, edge + 0.010, d);

    // Sphere mapping gives the interior depth.
    float2 p = uv / edge;
    float z = sqrt(max(0.0, 1.0 - dot(p, p)));
    float2 q = p * (1.0 + 0.4 * (1.0 - z)) * 1.55;
    float cs = cos(iSwirl);
    float sn = sin(iSwirl);
    q = float2(q.x * cs - q.y * sn, q.x * sn + q.y * cs);

    // Sine domain warp: continuous, liquid flow with no grid or seams.
    float amp = 0.34 + 0.32 * e;
    for (int i = 1; i < 5; i++) {
        float fi = float(i);
        q += (amp / fi) * sin(q.yx * (1.15 * fi) + iFlow * (0.9 + 0.35 * fi) + fi * 1.7);
    }
    float n1 = 0.5 + 0.5 * sin(q.x * 1.1 + iFlow * 0.7);
    float n2 = 0.5 + 0.5 * sin(q.y * 1.3 - iFlow * 0.55 + 1.3);

    half3 col = mix(cDeep.rgb, cMid.rgb, half(n1));
    col = mix(col, cLight.rgb, half(n2 * 0.7));
    float hl = smoothstep(0.5, 1.0, n1 * n2 + 0.3 * e);
    col = mix(col, cGlow.rgb, half(hl * 0.55));

    // Soft light from the top left, a faint specular sheen and a glassy brightening at the rim.
    float3 nrm = normalize(float3(p, z + 0.0001));
    float light = clamp(dot(nrm, normalize(float3(-0.42, -0.55, 0.72))), 0.0, 1.0);
    col *= half(0.70 + 0.40 * light);
    col += half(pow(light, 22.0) * 0.30);
    float fres = pow(1.0 - z, 3.0);
    col = mix(col, cLight.rgb, half(fres * 0.30));

    return half4(col * half(inside), half(inside));
}
"""

@RequiresApi(Build.VERSION_CODES.TIRAMISU)
@Composable
private fun ShaderOrb(anim: OrbAnimation, modifier: Modifier) {
    val shader = remember { RuntimeShader(ORB_SHADER) }
    val brush = remember(shader) { ShaderBrush(shader) }
    Box(
        modifier.drawWithCache {
            onDrawBehind {
                val pal = anim.palette()
                shader.setFloatUniform("iResolution", size.width, size.height)
                shader.setFloatUniform("iTime", anim.time.floatValue)
                shader.setFloatUniform("iFlow", anim.flow.floatValue)
                shader.setFloatUniform("iSwirl", anim.swirl.floatValue)
                shader.setFloatUniform("iEnergy", anim.energy.floatValue)
                shader.setFloatUniform("iPause", anim.weights[VoiceOrbState.Paused.ordinal].floatValue)
                shader.setFloatUniform("cDeep", pal[0].red, pal[0].green, pal[0].blue, 1f)
                shader.setFloatUniform("cMid", pal[1].red, pal[1].green, pal[1].blue, 1f)
                shader.setFloatUniform("cLight", pal[2].red, pal[2].green, pal[2].blue, 1f)
                shader.setFloatUniform("cGlow", pal[3].red, pal[3].green, pal[3].blue, 1f)
                drawRect(brush)
            }
        }
    )
}

/** Android 12 and older: soft radial blobs drifting inside a lit sphere. Same timing and palette. */
@Composable
private fun CanvasOrb(anim: OrbAnimation, modifier: Modifier) {
    Canvas(modifier) {
        val pal = anim.palette()
        val e = anim.energy.floatValue
        val f = anim.flow.floatValue
        val pause = anim.weights[VoiceOrbState.Paused.ordinal].floatValue
        val half = size.minDimension / 2f
        val c = center
        val r = half * 0.82f * (1f + 0.012f * sin(anim.time.floatValue * 1.05f)) * (1f + 0.11f * e) * (1f - 0.05f * pause)

        drawCircle(
            brush = Brush.radialGradient(listOf(pal[1], pal[0]), center = c + Offset(-r * 0.25f, -r * 0.3f), radius = r * 1.4f),
            radius = r, center = c,
        )
        val blobs = arrayOf(pal[2], pal[3], pal[1])
        for (i in blobs.indices) {
            val a = f * (0.9f + i * 0.35f) + i * 2.1f + anim.swirl.floatValue
            val o = Offset(cos(a) * r * 0.38f, sin(a * 1.3f) * r * 0.38f)
            val br = r * (0.75f + 0.15f * e)
            drawCircle(
                brush = Brush.radialGradient(
                    listOf(blobs[i].copy(alpha = if (i == 1) 0.45f else 0.7f), Color.Transparent),
                    center = c + o, radius = br,
                ),
                radius = r, center = c,
            )
        }
        drawCircle(
            brush = Brush.radialGradient(
                listOf(Color.White.copy(alpha = 0.28f), Color.Transparent),
                center = c + Offset(-r * 0.35f, -r * 0.42f), radius = r * 0.55f,
            ),
            radius = r, center = c,
        )
    }
}
