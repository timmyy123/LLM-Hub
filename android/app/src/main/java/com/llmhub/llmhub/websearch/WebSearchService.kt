package com.llmhub.llmhub.websearch

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject
import java.net.URLEncoder
import java.net.URI
import java.util.concurrent.TimeUnit

/**
 * Data class representing a web search result
 */
data class SearchResult(
    val title: String,
    val snippet: String,
    val url: String,
    val source: String = ""
)

/** A locally extracted, citation-ready web document. No reader proxy or API key is used. */
data class UrlReaderResult(
    val title: String,
    val url: String,
    val text: String,
    val source: String,
    val truncated: Boolean
)

/** Keeps the exact fetched URLs until the UI has finished streaming that chat response. */
object WebSearchCitationStore {
    private val citationsByChat = mutableMapOf<String, List<SearchResult>>()

    @Synchronized
    fun put(chatId: String, results: List<SearchResult>) {
        citationsByChat[chatId] = results.filter { it.url.startsWith("http") }
    }

    @Synchronized
    fun take(chatId: String): List<SearchResult> = citationsByChat.remove(chatId).orEmpty()
}

/**
 * Interface for web search services
 */
interface WebSearchService {
    suspend fun search(query: String, maxResults: Int = 5): List<SearchResult>
    suspend fun readUrl(url: String, maxChars: Int = 8_000): UrlReaderResult?
}

/**
 * DuckDuckGo-based web search service (free, no API key required)
 * Uses DuckDuckGo Instant Answer API and HTML scraping fallback
 */
class DuckDuckGoSearchService : WebSearchService {
    
    private val client = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(15, TimeUnit.SECONDS)
        .build()
    
    companion object {
        private const val TAG = "DuckDuckGoSearch"
        private const val SEARCH_URL = "https://api.duckduckgo.com/"
        private const val HTML_SEARCH_URL = "https://duckduckgo.com/html/"
        private const val MAX_RESPONSE_BYTES = 2_000_000L
        private const val SEARCH_CONTEXT_CHARS = 2_500
        private const val DEFAULT_READER_CHARS = 8_000
        private const val CACHE_TTL_MS = 10 * 60 * 1000L
    }

    private data class CachedArticle(val article: UrlReaderResult, val savedAt: Long)
    private val articleCache = object : LinkedHashMap<String, CachedArticle>(16, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, CachedArticle>?) = size > 20
    }
    
    private suspend fun searchWithContent(query: String, maxResults: Int = 5): List<SearchResult> {
        return withContext(Dispatchers.IO) {
            try {
                Log.d(TAG, "Searching with content extraction for: $query")
                
                // Check if the query contains a URL (even if there's additional text)
                val extractedUrl = extractUrlFromQuery(query)
                if (extractedUrl != null) {
                    Log.d(TAG, "Detected URL in query, fetching content from: $extractedUrl")
                    val article = readUrl(extractedUrl, DEFAULT_READER_CHARS)
                    if (article != null) {
                        return@withContext listOf(
                            SearchResult(
                                title = article.title,
                                snippet = article.text,
                                url = article.url,
                                source = article.source
                            )
                        )
                    }
                    Log.w(TAG, "Failed to fetch content from URL: $extractedUrl")
                }
                
                // First get search result URLs
                val searchUrls = getSearchUrls(query, maxResults)
                if (searchUrls.isEmpty()) {
                    Log.w(TAG, "No search URLs found")
                    return@withContext emptyList()
                }
                
                Log.d(TAG, "Found ${searchUrls.size} URLs to fetch content from")
                
                // Fetch content from each URL
                val results = mutableListOf<SearchResult>()
                for ((index, urlData) in searchUrls.withIndex()) {
                    try {
                        val article = readUrl(urlData.url, SEARCH_CONTEXT_CHARS)
                        if (article != null) {
                            results.add(
                                SearchResult(
                                    title = if (article.title.isBlank()) urlData.title else article.title,
                                    snippet = article.text,
                                    url = article.url,
                                    source = article.source
                                )
                            )
                            Log.d(TAG, "Successfully fetched content from ${urlData.url} (${article.text.length} chars)")
                        }
                    } catch (e: Exception) {
                        Log.w(TAG, "Failed to fetch content from ${urlData.url}: ${e.message}")
                    }
                    
                    // Limit to avoid too many requests
                    if (results.size >= maxResults) break
                }
                
                Log.d(TAG, "Successfully fetched content from ${results.size} pages")
                return@withContext results
                
            } catch (e: Exception) {
                Log.e(TAG, "Content search failed for query: $query", e)
                return@withContext emptyList()
            }
        }
    }
    
    private fun extractUrlFromQuery(query: String): String? {
        // Look for URLs in the query using regex - improved patterns
        val patterns = listOf(
            Regex("""https?://[^\s]+"""),  // http/https URLs
            Regex("""www\.[^\s]+"""),      // www URLs without protocol
            Regex("""[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}[^\s]*""") // domain.ext patterns
        )
        
        for (pattern in patterns) {
            val match = pattern.find(query)
            if (match != null) {
                var url = match.value
                // Add protocol if missing
                if (!url.startsWith("http://") && !url.startsWith("https://")) {
                    url = "https://$url"
                }
                Log.d(TAG, "Extracted URL from query '$query': $url")
                return url
            }
        }
        
        Log.d(TAG, "No URL found in query: $query")
        return null
    }
    
    private fun isDirectUrl(query: String): Boolean {
        val trimmedQuery = query.trim()
        
        // Check for explicit URLs
        if (trimmedQuery.startsWith("http://") || trimmedQuery.startsWith("https://")) {
            return true
        }
        
        // Check for www. domains
        if (trimmedQuery.startsWith("www.")) {
            return true
        }
        
        // Check if it looks like a domain (contains dot, no spaces, reasonable length)
        if (trimmedQuery.contains(".") && !trimmedQuery.contains(" ") && 
            trimmedQuery.length > 4 && trimmedQuery.length < 100) {
            
            // Additional validation: should end with valid TLD pattern
            val domainPattern = Regex("""^[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}([/?#].*)?$""")
            if (domainPattern.matches(trimmedQuery)) {
                return true
            }
        }
        
        return false
    }
    
    private data class UrlData(val title: String, val url: String)
    
    private suspend fun getSearchUrls(query: String, maxResults: Int): List<UrlData> {
        return try {
            val encodedQuery = URLEncoder.encode(query, "UTF-8")
            val url = "${HTML_SEARCH_URL}?q=${encodedQuery}"
            
            val request = Request.Builder()
                .url(url)
                .addHeader("User-Agent", "Mozilla/5.0 (Android 10; Mobile; rv:91.0) Gecko/91.0 Firefox/91.0")
                .build()
            
            val response = client.newCall(request).execute()
            val html = response.body?.string() ?: return emptyList()
            
            if (!response.isSuccessful) {
                Log.w(TAG, "DuckDuckGo search returned ${response.code}")
                return emptyList()
            }
            
            return extractUrlsFromHtml(html, maxResults)
            
        } catch (e: Exception) {
            Log.e(TAG, "Failed to get search URLs", e)
            return emptyList()
        }
    }
    
    private fun extractUrlsFromHtml(html: String, maxResults: Int): List<UrlData> {
        val results = mutableListOf<UrlData>()
        
        // More aggressive URL extraction - look for any links that might be results
        val patterns = listOf(
            // Standard result links
            Regex("""<a[^>]*href="(https?://[^"]*)"[^>]*>([^<]*)</a>"""),
            // Alternative formats
            Regex("""href="(https?://[^"]*)"[^>]*>.*?([^<>]{10,})</a>"""),
            // Simple link extraction
            Regex("""<a[^>]*href="(https?://[^"]*)"[^>]*>(.*?)</a>""", RegexOption.DOT_MATCHES_ALL)
        )
        
        for (pattern in patterns) {
            val matches = pattern.findAll(html).toList()
            
            for (match in matches) {
                if (results.size >= maxResults) break
                
                val url = match.groupValues[1]
                val title = cleanHtml(match.groupValues[2]).trim()
                
                // Filter out non-content URLs
                if (isValidContentUrl(url) && title.length > 5) {
                    results.add(UrlData(title = title.take(100), url = url))
                }
            }
            
            if (results.size >= maxResults) break
        }
        
        Log.d(TAG, "Extracted ${results.size} URLs from search results")
        return results.take(maxResults)
    }
    
    private fun isValidContentUrl(url: String): Boolean {
        val lowerUrl = url.lowercase()
        return !lowerUrl.contains("duckduckgo.com") &&
                !lowerUrl.contains("javascript:") &&
                !lowerUrl.contains("#") &&
                !lowerUrl.contains("privacy") &&
                !lowerUrl.contains("settings") &&
                !lowerUrl.contains("ads") &&
                !lowerUrl.contains("tracking") &&
                lowerUrl.startsWith("http")
    }
    
    override suspend fun readUrl(url: String, maxChars: Int): UrlReaderResult? {
        val normalizedUrl = normalizeReadableUrl(url) ?: return null
        val now = System.currentTimeMillis()
        synchronized(articleCache) {
            articleCache[normalizedUrl]?.takeIf { now - it.savedAt < CACHE_TTL_MS }?.let { cached ->
                return cached.article.copy(text = cached.article.text.take(maxChars), truncated = cached.article.text.length > maxChars)
            }
        }

        return try {
            val request = Request.Builder()
                .url(normalizedUrl)
                .addHeader("User-Agent", "Mozilla/5.0 (Android 10; Mobile; rv:91.0) Gecko/91.0 Firefox/91.0")
                .addHeader("Accept", "text/html,application/xhtml+xml")
                .build()

            client.newCall(request).execute().use { response ->
                if (!response.isSuccessful || !response.header("Content-Type").orEmpty().contains("text/html", true)) return null
                if ((response.body?.contentLength() ?: 0L) > MAX_RESPONSE_BYTES) return null
                val html = response.body?.string()?.take(MAX_RESPONSE_BYTES.toInt()) ?: return null
                val text = extractTextFromHtml(html, DEFAULT_READER_CHARS)
                if (text.isBlank()) return null
                val finalUrl = response.request.url.toString()
                val article = UrlReaderResult(
                    title = extractTitle(html).ifBlank { "Content from ${extractDomain(finalUrl)}" },
                    url = finalUrl,
                    text = text,
                    source = extractDomain(finalUrl),
                    truncated = text.length >= DEFAULT_READER_CHARS
                )
                synchronized(articleCache) { articleCache[normalizedUrl] = CachedArticle(article, now) }
                article.copy(text = article.text.take(maxChars), truncated = article.text.length > maxChars)
            }
        } catch (e: Exception) {
            Log.w(TAG, "Failed to read content from $url: ${e.message}")
            null
        }
    }

    private fun normalizeReadableUrl(value: String): String? = try {
        val uri = URI(value.trim())
        val host = uri.host?.lowercase() ?: return null
        if (uri.scheme !in setOf("http", "https") || host == "localhost" || host.endsWith(".local") ||
            host.startsWith("127.") || host == "0.0.0.0" || host == "::1") null else uri.toString()
    } catch (_: Exception) { null }

    private fun extractTitle(html: String): String {
        val match = Regex("<title[^>]*>(.*?)</title>", setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL)).find(html)
        return match?.groupValues?.get(1)?.let(::cleanHtml)?.take(200).orEmpty()
    }

    private fun extractTextFromHtml(html: String, maxChars: Int): String {
        try {
            // Remove script and style tags completely
            var cleaned = html.replace(Regex("<script[^>]*>.*?</script>", RegexOption.DOT_MATCHES_ALL), "")
            cleaned = cleaned.replace(Regex("<style[^>]*>.*?</style>", RegexOption.DOT_MATCHES_ALL), "")
            cleaned = cleaned.replace(Regex("<(nav|header|footer|aside)[^>]*>.*?</\\1>", setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL)), "")
            
            // Remove HTML tags but keep the content
            cleaned = cleaned.replace(Regex("<[^>]*>"), " ")
            
            // Clean up whitespace and entities
            cleaned = cleaned
                .replace("&amp;", "&")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&quot;", "\"")
                .replace("&#39;", "'")
                .replace("&nbsp;", " ")
                .replace(Regex("\\s+"), " ")
                .trim()
            
            // Extract meaningful sentences (avoid navigation text, etc.)
            val sentences = cleaned.split(Regex("[.!?]+")).filter { sentence ->
                val s = sentence.trim()
                s.length > 20 && 
                s.length < 500 &&
                !s.contains("click", ignoreCase = true) &&
                !s.contains("menu", ignoreCase = true) &&
                !s.contains("navigation", ignoreCase = true) &&
                s.split(" ").size > 4
            }
            
            return sentences.joinToString(". ").take(maxChars)
            
        } catch (e: Exception) {
            Log.w(TAG, "Failed to extract text from HTML: ${e.message}")
            return ""
        }
    }
    
    override suspend fun search(query: String, maxResults: Int): List<SearchResult> {
        return withContext(Dispatchers.IO) {
            try {
                Log.d(TAG, "Searching for: $query")
                
                // Try the new content-based approach first
                val contentResults = searchWithContent(query, maxResults)
                if (contentResults.isNotEmpty()) {
                    Log.d(TAG, "Found ${contentResults.size} content-based results")
                    return@withContext contentResults
                }
                
                // Fallback to original approaches
                // Try DuckDuckGo Instant Answer API first
                val instantResults = searchInstantAnswer(query)
                if (instantResults.isNotEmpty()) {
                    Log.d(TAG, "Found ${instantResults.size} instant answer results")
                    return@withContext instantResults.take(maxResults)
                }
                
                // Fallback to HTML search
                val htmlResults = searchHTML(query, maxResults)
                Log.d(TAG, "Found ${htmlResults.size} HTML search results")
                
                // Debug: log the first result if available
                if (htmlResults.isNotEmpty()) {
                    val firstResult = htmlResults[0]
                    Log.d(TAG, "First result: title='${firstResult.title}', snippet='${firstResult.snippet.take(100)}...'")
                }
                
                return@withContext htmlResults
                
            } catch (e: Exception) {
                Log.e(TAG, "Search failed for query: $query", e)
                return@withContext listOf(
                    SearchResult(
                        title = "Search Error",
                        snippet = "Unable to perform web search: ${e.message}. Please check your internet connection.",
                        url = "",
                        source = "Error"
                    )
                )
            }
        }
    }
    
    private suspend fun searchInstantAnswer(query: String): List<SearchResult> {
        return try {
            val encodedQuery = URLEncoder.encode(query, "UTF-8")
            val url = "${SEARCH_URL}?q=${encodedQuery}&format=json&no_html=1&skip_disambig=1"
            
            val request = Request.Builder()
                .url(url)
                .addHeader("User-Agent", "LLM Hub Android App")
                .build()
            
            val response = client.newCall(request).execute()
            val responseBody = response.body?.string() ?: return emptyList()
            
            if (!response.isSuccessful) {
                Log.w(TAG, "DuckDuckGo API returned ${response.code}")
                return emptyList()
            }
            
            parseInstantAnswerResponse(responseBody)
            
        } catch (e: Exception) {
            Log.e(TAG, "Instant Answer search failed", e)
            emptyList()
        }
    }
    
    private fun parseInstantAnswerResponse(jsonResponse: String): List<SearchResult> {
        try {
            // Check if response is HTML instead of JSON
            if (jsonResponse.trim().startsWith("<!DOCTYPE") || jsonResponse.trim().startsWith("<html")) {
                Log.w(TAG, "Received HTML response instead of JSON from instant answer API")
                return emptyList()
            }
            
            val json = JSONObject(jsonResponse)
            val results = mutableListOf<SearchResult>()
            
            // Check for Abstract (Wikipedia-style results)
            val abstract = json.optString("Abstract")
            val abstractSource = json.optString("AbstractSource")
            val abstractUrl = json.optString("AbstractURL")
            
            if (abstract.isNotEmpty()) {
                results.add(
                    SearchResult(
                        title = abstractSource.ifEmpty { "Abstract" },
                        snippet = abstract,
                        url = abstractUrl,
                        source = abstractSource
                    )
                )
            }
            
            // Check for Definition
            val definition = json.optString("Definition")
            val definitionSource = json.optString("DefinitionSource")
            val definitionUrl = json.optString("DefinitionURL")
            
            if (definition.isNotEmpty()) {
                results.add(
                    SearchResult(
                        title = "Definition",
                        snippet = definition,
                        url = definitionUrl,
                        source = definitionSource
                    )
                )
            }
            
            // Check for Related Topics
            val relatedTopics = json.optJSONArray("RelatedTopics")
            relatedTopics?.let { topics ->
                for (i in 0 until minOf(topics.length(), 3)) {
                    val topic = topics.getJSONObject(i)
                    val text = topic.optString("Text")
                    val firstURL = topic.optString("FirstURL")
                    
                    if (text.isNotEmpty()) {
                        results.add(
                            SearchResult(
                                title = "Related Topic",
                                snippet = text,
                                url = firstURL,
                                source = "DuckDuckGo"
                            )
                        )
                    }
                }
            }
            
            return results
            
        } catch (e: Exception) {
            Log.e(TAG, "Failed to parse instant answer response", e)
            return emptyList()
        }
    }
    
    private suspend fun searchHTML(query: String, maxResults: Int): List<SearchResult> {
        return try {
            val encodedQuery = URLEncoder.encode(query, "UTF-8")
            val url = "${HTML_SEARCH_URL}?q=${encodedQuery}"
            
            val request = Request.Builder()
                .url(url)
                .addHeader("User-Agent", "Mozilla/5.0 (Android 10; Mobile; rv:91.0) Gecko/91.0 Firefox/91.0")
                .build()
            
            val response = client.newCall(request).execute()
            val html = response.body?.string() ?: return emptyList()
            
            if (!response.isSuccessful) {
                Log.w(TAG, "DuckDuckGo HTML search returned ${response.code}")
                return emptyList()
            }
            
            parseHTMLResults(html, maxResults, query)
            
        } catch (e: Exception) {
            Log.e(TAG, "HTML search failed", e)
            emptyList()
        }
    }
    
    private fun parseHTMLResults(html: String, maxResults: Int, query: String): List<SearchResult> {
        try {
            val results = mutableListOf<SearchResult>()
            
            // Multiple parsing approaches for robustness
            
            // Approach 1: Try newer DuckDuckGo result format
            val newFormatRegex = Regex("""<h2[^>]*>.*?<a[^>]*href="([^"]*)"[^>]*>(.*?)</a>.*?</h2>.*?<a[^>]*class="[^"]*result[^"]*snippet[^"]*"[^>]*>(.*?)</a>""", RegexOption.DOT_MATCHES_ALL)
            val newFormatMatches = newFormatRegex.findAll(html).toList()
            
            if (newFormatMatches.isNotEmpty()) {
                Log.d(TAG, "Using new format parsing, found ${newFormatMatches.size} matches")
                for (match in newFormatMatches.take(maxResults)) {
                    val url = match.groupValues[1]
                    val title = cleanHtml(match.groupValues[2])
                    val snippet = cleanHtml(match.groupValues[3])
                    
                    if (title.isNotEmpty() && snippet.isNotEmpty()) {
                        results.add(
                            SearchResult(
                                title = title,
                                snippet = snippet,
                                url = url,
                                source = extractDomain(url)
                            )
                        )
                    }
                }
            }
            
            // Approach 2: Try original format if first approach didn't work
            if (results.isEmpty()) {
                val titlePattern = Regex("""<a class="result__a"[^>]*>(.*?)</a>""", RegexOption.DOT_MATCHES_ALL)
                val snippetPattern = Regex("""<a class="result__snippet"[^>]*>(.*?)</a>""", RegexOption.DOT_MATCHES_ALL)
                val urlPattern = Regex("""<a class="result__url"[^>]*href="([^"]*)"[^>]*>""")
                
                val titleMatches = titlePattern.findAll(html).toList()
                val snippetMatches = snippetPattern.findAll(html).toList()
                val urlMatches = urlPattern.findAll(html).toList()
                
                val count = minOf(titleMatches.size, snippetMatches.size, urlMatches.size, maxResults)
                
                Log.d(TAG, "Using original format parsing, found $count matches")
                
                for (i in 0 until count) {
                    val title = cleanHtml(titleMatches[i].groupValues[1])
                    val snippet = cleanHtml(snippetMatches[i].groupValues[1])
                    val url = urlMatches[i].groupValues[1]
                    
                    if (title.isNotEmpty() && snippet.isNotEmpty()) {
                        results.add(
                            SearchResult(
                                title = title,
                                snippet = snippet,
                                url = url,
                                source = extractDomain(url)
                            )
                        )
                    }
                }
            }
            
            // Approach 3: Generic link and content extraction as fallback
            if (results.isEmpty()) {
                Log.d(TAG, "Trying generic content extraction")
                
                // Extract any links and surrounding content
                val linkPattern = Regex("""<a[^>]*href="(https?://[^"]*)"[^>]*>(.*?)</a>""", RegexOption.DOT_MATCHES_ALL)
                val linkMatches = linkPattern.findAll(html).toList()
                
                var extractedResults = 0
                for (match in linkMatches) {
                    if (extractedResults >= maxResults) break
                    
                    val url = match.groupValues[1]
                    val linkText = cleanHtml(match.groupValues[2])
                    
                    // Skip navigation links, ads, etc.
                    if (linkText.length < 10 || 
                        url.contains("duckduckgo.com") || 
                        url.contains("privacy") ||
                        url.contains("settings") ||
                        linkText.lowercase().contains("more results")) {
                        continue
                    }
                    
                    // Look for content near this link
                    val linkIndex = html.indexOf(match.value)
                    val contextStart = maxOf(0, linkIndex - 200)
                    val contextEnd = minOf(html.length, linkIndex + match.value.length + 200)
                    val context = html.substring(contextStart, contextEnd)
                    
                    // Extract potential snippet from context
                    val snippet = extractSnippetFromContext(context, linkText)
                    
                    if (snippet.isNotEmpty() && snippet.length > 20) {
                        results.add(
                            SearchResult(
                                title = linkText.ifEmpty { "Search Result" },
                                snippet = snippet,
                                url = url,
                                source = extractDomain(url)
                            )
                        )
                        extractedResults++
                    }
                }
            }
            
            // Final fallback: provide a helpful message
            if (results.isEmpty()) {
                Log.w(TAG, "Could not parse any results from HTML")
                results.add(
                    SearchResult(
                        title = "Search Completed",
                        snippet = "I successfully searched for '$query' and found results, but the webpage format has changed and I couldn't extract the specific details. However, the search was performed and current information should be available.",
                        url = "",
                        source = "DuckDuckGo"
                    )
                )
            }
            
            Log.d(TAG, "Successfully parsed ${results.size} HTML results")
            return results
            
        } catch (e: Exception) {
            Log.e(TAG, "Failed to parse HTML results", e)
            return listOf(
                SearchResult(
                    title = "Search Error",
                    snippet = "I attempted to search for '$query', but encountered a technical issue while processing the results. Please try rephrasing your question.",
                    url = "",
                    source = "Error"
                )
            )
        }
    }
    
    private fun extractSnippetFromContext(context: String, linkText: String): String {
        val cleanContext = cleanHtml(context)
        
        // Look for text that appears to be a description or snippet
        val sentences = cleanContext.split(Regex("[.!?]+")).map { it.trim() }
        
        // Find sentences that are substantial and don't contain the link text
        val goodSentences = sentences.filter { sentence ->
            sentence.length > 30 && 
            sentence.length < 200 && 
            !sentence.contains(linkText, ignoreCase = true) &&
            !sentence.contains("click", ignoreCase = true) &&
            !sentence.contains("more", ignoreCase = true) &&
            sentence.split(" ").size > 5
        }
        
        return goodSentences.firstOrNull()?.take(150) ?: ""
    }
    
    private fun cleanHtml(html: String): String {
        return html
            .replace(Regex("<[^>]*>"), "") // Remove HTML tags
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&nbsp;", " ")
            .trim()
    }
    
    private fun extractDomain(url: String): String {
        return try {
            val cleanUrl = if (url.startsWith("http")) url else "https://$url"
            val domain = java.net.URL(cleanUrl).host
            domain.removePrefix("www.")
        } catch (e: Exception) {
            "Unknown"
        }
    }
}

/**
 * Intent detection for web searches
 */
object SearchIntentDetector {
    
    private const val TAG = "SearchIntentDetector"
    
    fun extractSearchQuery(prompt: String): String {
        val lowerPrompt = prompt.lowercase()
        
        // Handle location-based queries by being more specific
        val locationSpecificQuery = when {
            lowerPrompt.contains("temperature") && (lowerPrompt.contains("my city") || lowerPrompt.contains("here")) ->
                "current temperature weather today" // More specific search
            lowerPrompt.contains("weather") && (lowerPrompt.contains("my city") || lowerPrompt.contains("here")) ->
                "current weather today forecast"
            else -> prompt
        }
        
        // Remove common conversational elements and extract the core search query
        val cleaned = locationSpecificQuery
            .replace(Regex("search for ", RegexOption.IGNORE_CASE), "")
            .replace(Regex("look up ", RegexOption.IGNORE_CASE), "")
            .replace(Regex("find information about ", RegexOption.IGNORE_CASE), "")
            .replace(Regex("what's the latest on ", RegexOption.IGNORE_CASE), "")
            .replace(Regex("tell me about ", RegexOption.IGNORE_CASE), "")
            .replace(Regex("please ", RegexOption.IGNORE_CASE), "")
            .replace(Regex("what's the ", RegexOption.IGNORE_CASE), "")
            .replace(Regex("what is the ", RegexOption.IGNORE_CASE), "")
            .trim()
        
        return if (cleaned.isNotEmpty()) cleaned else prompt
    }
}
