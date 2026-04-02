package com.example.voiceassistant

import android.animation.ObjectAnimator
import android.animation.PropertyValuesHolder
import android.animation.ValueAnimator
import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.speech.RecognizerIntent
import android.speech.tts.TextToSpeech
import android.view.LayoutInflater
import android.view.animation.AccelerateDecelerateInterpolator
import android.widget.Button
import android.widget.EditText
import android.widget.ImageButton
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.floatingactionbutton.FloatingActionButton
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import java.util.*

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    private lateinit var btnSpeak: FloatingActionButton
    private lateinit var btnSettings: ImageButton
    private lateinit var tvStatus: TextView
    private lateinit var chatRecyclerView: RecyclerView

    private lateinit var tts: TextToSpeech
    private lateinit var chatAdapter: ChatAdapter
    private val chatList = mutableListOf<ChatMessage>()

    private val SPEECH_REQUEST_CODE = 0
    private var isListening = false
    private var pulseAnimator: ObjectAnimator? = null

    // SharedPreferences to save dynamic IP
    private val PREFS_NAME = "VoiceAppPrefs"
    private val KEY_IP = "SERVER_IP"
    private val DEFAULT_IP = "192.168.16.115"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        btnSpeak = findViewById(R.id.btnSpeak)
        btnSettings = findViewById(R.id.btnSettings)
        tvStatus = findViewById(R.id.tvStatus)
        chatRecyclerView = findViewById(R.id.chatRecyclerView)

        // Setup RecyclerView
        chatAdapter = ChatAdapter(chatList)
        val layoutManager = LinearLayoutManager(this).apply { stackFromEnd = true }
        chatRecyclerView.layoutManager = layoutManager
        chatRecyclerView.adapter = chatAdapter

        // Initialize Native TTS
        tts = TextToSpeech(this, this)

        // Intro message
        addMessage(ChatMessage("Welcome to Phi-3 Pro. How can I assist you today?", false))

        btnSpeak.setOnClickListener {
            startVoiceRecognition()
        }

        btnSettings.setOnClickListener {
            showSettingsDialog()
        }
    }

    private fun addMessage(message: ChatMessage) {
        chatList.add(message)
        chatAdapter.notifyItemInserted(chatList.size - 1)
        chatRecyclerView.smoothScrollToPosition(chatList.size - 1)
    }

    // ==========================================
    // 🎨 UI ANIMATIONS
    // ==========================================
    private fun startPulseAnimation() {
        if (pulseAnimator == null) {
            val scaleX = PropertyValuesHolder.ofFloat("scaleX", 1f, 1.2f)
            val scaleY = PropertyValuesHolder.ofFloat("scaleY", 1f, 1.2f)
            pulseAnimator = ObjectAnimator.ofPropertyValuesHolder(btnSpeak, scaleX, scaleY).apply {
                duration = 600
                repeatCount = ValueAnimator.INFINITE
                repeatMode = ValueAnimator.REVERSE
                interpolator = AccelerateDecelerateInterpolator()
            }
        }
        pulseAnimator?.start()
        tvStatus.text = "Listening deeply..."
        tvStatus.setTextColor(android.graphics.Color.parseColor("#03DAC5"))
    }

    private fun stopPulseAnimation(newStatus: String) {
        pulseAnimator?.cancel()
        btnSpeak.scaleX = 1f
        btnSpeak.scaleY = 1f
        tvStatus.text = newStatus
        tvStatus.setTextColor(android.graphics.Color.parseColor("#BB86FC"))
    }

    // ==========================================
    // ⚙️ DYNAMIC NETWORK CONFIG
    // ==========================================
    private fun getApiUrl(): String {
        val prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val ip = prefs.getString(KEY_IP, DEFAULT_IP)
        return "http://$ip:8000/api/chat"
    }

    private fun showSettingsDialog() {
        val dialogView = LayoutInflater.from(this).inflate(R.layout.dialog_settings, null)
        val etIpAddress = dialogView.findViewById<EditText>(R.id.etIpAddress)
        val btnSave = dialogView.findViewById<Button>(R.id.btnSave)
        val btnCancel = dialogView.findViewById<Button>(R.id.btnCancel)

        val prefs = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        etIpAddress.setText(prefs.getString(KEY_IP, DEFAULT_IP))

        val dialog = AlertDialog.Builder(this)
            .setView(dialogView)
            .create()

        btnCancel.setOnClickListener { dialog.dismiss() }
        btnSave.setOnClickListener {
            val newIp = etIpAddress.text.toString().trim()
            if (newIp.isNotEmpty()) {
                prefs.edit().putString(KEY_IP, newIp).apply()
                Toast.makeText(this, "IP Saved Successfully!", Toast.LENGTH_SHORT).show()
                dialog.dismiss()
            }
        }
        dialog.show()
    }

    // ==========================================
    // 🎙 SPEECH TO TEXT
    // ==========================================
    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            tts.language = Locale.US
        }
    }

    private fun startVoiceRecognition() {
        startPulseAnimation()
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_PROMPT, "Speak now in English or Telugu...")
            // ✅ Enable bilingual recognition: Telugu + English
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "te-IN")
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, "te-IN")
            putExtra(RecognizerIntent.EXTRA_ONLY_RETURN_LANGUAGE_PREFERENCE, false)
            putExtra(
                RecognizerIntent.EXTRA_SUPPORTED_LANGUAGES,
                arrayListOf("te-IN", "en-IN")
            )
        }
        try {
            startActivityForResult(intent, SPEECH_REQUEST_CODE)
        } catch (e: Exception) {
            stopPulseAnimation("Error: No Speech Engine found")
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        stopPulseAnimation("Processing on PC GPU...")

        if (requestCode == SPEECH_REQUEST_CODE && resultCode == RESULT_OK && data != null) {
            val results = data.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)
            val spokenText = results?.get(0) ?: ""

            addMessage(ChatMessage(spokenText, true))
            sendTextToBackend(spokenText)
        } else {
            tvStatus.text = "Tap to Speak"
        }
    }

    // ==========================================
    // 🌐 NETWORK TRANSFER
    // ==========================================
    private fun sendTextToBackend(text: String) {
        CoroutineScope(Dispatchers.IO).launch {
            try {
                val url = URL(getApiUrl())
                val conn = url.openConnection() as HttpURLConnection
                conn.requestMethod = "POST"
                conn.setRequestProperty("Content-Type", "application/json; charset=UTF-8")
                conn.doOutput = true

                val jsonParam = JSONObject()
                jsonParam.put("text", text)
                jsonParam.put("lang", "auto")

                val writer = OutputStreamWriter(conn.outputStream, "UTF-8")
                writer.write(jsonParam.toString())
                writer.flush()
                writer.close()

                val responseCode = conn.responseCode
                if (responseCode == HttpURLConnection.HTTP_OK) {
                    val responseStr = conn.inputStream.bufferedReader().use { it.readText() }
                    val responseJson = JSONObject(responseStr)
                    
                    val finalResponse = responseJson.getString("final_response")
                    val detectedLang = responseJson.getString("detected_lang")

                    withContext(Dispatchers.Main) {
                        addMessage(ChatMessage(finalResponse, false))
                        tvStatus.text = "Tap to Speak"
                        
                        if (detectedLang == "te") tts.language = Locale("te", "IN")
                        else tts.language = Locale("en", "US")
                        
                        tts.speak(finalResponse, TextToSpeech.QUEUE_FLUSH, null, null)
                    }
                } else {
                    withContext(Dispatchers.Main) { tvStatus.text = "Server Error: $responseCode" }
                }
                conn.disconnect()
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    tvStatus.text = "Connection Failed. Map IP in Settings."
                    addMessage(ChatMessage("System Error: Ensure Uvicorn server is running and IP matches network.", false))
                }
            }
        }
    }

    override fun onDestroy() {
        if (this::tts.isInitialized) {
            tts.stop()
            tts.shutdown()
        }
        super.onDestroy()
    }
}
