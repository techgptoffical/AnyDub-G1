"""Shared audition scenes so every voice engine is compared on identical Hindi lines."""

# (scene id, intended delivery, gender of the character, emotion key, Hindi dubbing line)
SCENES = [
    ("urgent-warning", "Urgent warning to a friend", "male", "fear", "नीचे झुको! वो हमें देख लेंगे।"),
    ("reassurance", "Quiet reassurance", "male", "calm", "डरो मत। मैं यहीं हूँ, तुम्हारे साथ।"),
    ("sarcasm", "Dry sarcastic disbelief", "female", "sarcasm", "अच्छा, तो यही था तुम्हारा शानदार प्लान?"),
    ("mission", "Clear mission instruction", "male", "neutral", "मीरा, सात बजे पुल के पास मिलना। दूसरा रास्ता बंद है।"),
    ("anger", "Angry threat", "male", "anger", "तुझे सच में लगा था कि तू मुझसे भाग सकता है?"),
    ("fear", "Frightened whisper", "female", "whisper", "श्श्... कोई आ रहा है। हिलना मत।"),
    ("grief", "Grief, holding back tears", "male", "sad", "मुझे माफ़ करना... मैं उसे बचा नहीं पाया।"),
    ("joy", "Excited celebration", "female", "happy", "हाँ! यकीन नहीं होता, ये सच में काम कर गया!"),
]
