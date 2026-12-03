package com.llmhub.llmhub.components

import androidx.compose.foundation.ScrollState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.snapshotFlow

/**
 * For a `verticalScroll(scrollState, reverseScrolling = true)` area whose text streams in: the scroll position is measured
 * from the bottom, so while the user is at the bottom the last line stays there and earlier text moves up in the same
 * frame, as in AI Chat (whose list uses reverseLayout). Scrolling to the bottom after the text had grown was one frame
 * late and showed each new line below the old text before the jump, which looked like a stretch.
 *
 * While [active] and the user has scrolled up to read, this keeps what they are reading still as the text below grows.
 */
@Composable
fun FollowBottomWhileStreaming(scrollState: ScrollState, active: Boolean) {
    LaunchedEffect(scrollState, active) {
        if (!active) return@LaunchedEffect
        // A new request starts at the bottom (value 0 in reverse scrolling), as sending does in AI Chat.
        if (!scrollState.isScrollInProgress) scrollState.scrollTo(0)
        var lastMax = scrollState.maxValue
        snapshotFlow { scrollState.maxValue }.collect { max ->
            val grown = max - lastMax
            lastMax = max
            // At the bottom (value 0 in reverse scrolling) nothing is needed. A user drag or fling has priority.
            if (grown > 0 && scrollState.value > FOLLOW_SLACK_PX && !scrollState.isScrollInProgress) {
                scrollState.scrollTo(scrollState.value + grown)
            }
        }
    }
}

/** How far above the bottom (px) still counts as "at the bottom". */
private const val FOLLOW_SLACK_PX = 48
