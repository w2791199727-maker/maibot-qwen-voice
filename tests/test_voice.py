"""Offline behavior checks. No active bot, network or real credentials required."""
import base64
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import plugin as voice


def settings(**overrides):
    fields = dict(base_url="https://ws-example.cn-beijing.maas.aliyuncs.com/api/v1",
                  api_key="unit-test", voice_id="example")
    return voice.VoiceSettings(**{**fields, **overrides})


def reply_tool():
    return {"function": {"name": "reply", "parameters": {"properties": {
        "attach_voice": {"description": "来自宿主的其他说明"}
    }}}}


class VoiceTests(unittest.IsolatedAsyncioTestCase):
    def test_unconfigured_panel_and_secret_handling(self):
        state = voice.QwenAudioTTSPlugin.panel_state
        self.assertFalse(state(None)["has_api_key"])
        configured = settings()
        panel = state(configured)
        self.assertTrue(panel["has_api_key"])
        self.assertNotIn(configured.api_key, json.dumps(panel))
        self.assertNotIn("api_key", panel)

    def test_guidance_preserves_other_plugins_and_does_not_accumulate(self):
        tool, items = reply_tool(), []
        prefs = voice.VoiceGuidance(autonomous_voice=False, prefer_requested_voice=True)
        for _ in range(2):
            self.assertTrue(voice.apply_guidance(items, [tool], prefs))
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["parts"][0]["text"].count(voice.REPLY_HINT), 1)
        hint = tool["function"]["parameters"]["properties"]["attach_voice"]["description"]
        self.assertIn("来自宿主的其他说明", hint)
        self.assertIn("明确要求", hint)
        self.assertEqual(hint.count(voice.VOICE_MODES), 1)

    def test_no_voice_parameter_leaves_messages_untouched(self):
        items = []
        self.assertFalse(voice.apply_guidance(items, [{"function": {"name": "reply"}}], settings()))
        self.assertEqual(items, [])

    async def test_blank_key_retains_saved_value(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "voice-settings.json"
            original = settings(autonomous_voice=False)
            voice.save_settings(path, original)
            fake = SimpleNamespace(settings_path=path, _save_lock=voice.asyncio.Lock(),
                                   panel_state=voice.QwenAudioTTSPlugin.panel_state)
            panel = await voice.QwenAudioTTSPlugin.settings_save(
                fake, original.base_url, original.model, "another-voice", False, api_key="")
            self.assertEqual(voice.read_settings(path).api_key, original.api_key)
            self.assertEqual(panel["voice_id"], "another-voice")
            self.assertFalse(panel["autonomous_voice"])

    async def test_invalid_tags_or_timeout_fall_back_to_original(self):
        for value in ('["unknown", null]', '[]', 'not JSON', TimeoutError()):
            generate = AsyncMock(return_value={"success": True, "response": value})
            if isinstance(value, Exception):
                generate.side_effect = value
            fake = SimpleNamespace(ctx=SimpleNamespace(llm=SimpleNamespace(generate=generate), logger=Mock()))
            text = "你好。晚安。"
            self.assertEqual(await voice.QwenAudioTTSPlugin.add_emotion(fake, text), text)

    async def test_only_the_spoken_copy_receives_emotion(self):
        generate = AsyncMock(return_value={"success": True, "response": '[null, "whispers"]'})
        fake = SimpleNamespace(ctx=SimpleNamespace(llm=SimpleNamespace(generate=generate), logger=Mock()),
                               settings_path=Path('unused'))
        fake.add_emotion = lambda text: voice.QwenAudioTTSPlugin.add_emotion(fake, text)
        request = {"model_identifier": voice.MODEL, "text": "你好。晚安。"}
        with patch.object(voice, 'read_settings', return_value=settings(emotion_enabled=True)), \
             patch.object(voice, 'synthesize', return_value=b'audio') as synth:
            result = await voice.QwenAudioTTSPlugin.speech_provider(fake, 'audio_synthesis', request)
        self.assertEqual(synth.call_args.args[1], "你好。[whispers]晚安。")
        self.assertEqual(request["text"], "你好。晚安。")
        self.assertEqual(base64.b64decode(result['audio_base64']), b'audio')

    def test_cloud_request_and_repaired_wav_header(self):
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wav:
            wav.setparams((1, 2, 24000, 0, 'NONE', ''))
            wav.writeframes(bytes(96))
        data = bytearray(buffer.getvalue())
        data[4:8] = data[40:44] = b'\xff' * 4
        metadata = {"output": {"audio": {"url": "http://sample.oss-cn-beijing.aliyuncs.com/audio.wav"}}}
        sender = Mock()
        sender.open.side_effect = [io.BytesIO(json.dumps(metadata).encode()), io.BytesIO(data)]
        conf = settings(model="qwen-audio-3.1-tts-flash")
        with patch.object(voice, 'build_opener', return_value=sender):
            audio = voice.synthesize(conf, 'Hi')
        body = json.loads(sender.open.call_args_list[0].args[0].data)
        self.assertEqual((body['model'], body['input']['voice']), (conf.model, conf.voice_id))
        self.assertEqual(sender.open.call_args_list[1].args[0], 'https://sample.oss-cn-beijing.aliyuncs.com/audio.wav')
        with wave.open(io.BytesIO(audio), 'rb') as normalized:
            self.assertEqual(normalized.getnframes(), 48)
