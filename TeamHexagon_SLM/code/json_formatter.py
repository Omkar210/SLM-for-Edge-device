import re

# Recommended slot schemas per intent
ALLOWED_SLOTS_PER_INTENT = {
    "PlayMusic": {"artist", "music_item", "playlist", "service", "sort", "year", "genre", "track", "album"},
    "AddToPlaylist": {"playlist", "music_item", "artist", "entity_name", "playlist_owner", "sort"},
    "GetWeather": {"city", "timeRange", "state", "country", "condition_description", "spatial_relation", "current_location", "condition_temperature"},
    "BookRestaurant": {"restaurant_type", "restaurant_name", "party_size_number", "party_size_description", "city", "timeRange", "cuisine", "state", "spatial_relation", "poi", "sort", "served_dish", "facility"},
    "RateBook": {"object_name", "object_type", "rating_value", "rating_unit", "best_rating"},
    "SearchCreativeWork": {"object_name", "object_type", "movie_name", "movie_type"},
    "SearchScreeningEvent": {"movie_name", "movie_type", "object_name", "object_type", "timeRange", "spatial_relation", "location_name", "object_location_type"}
}

# Cross-intent slot remappings
SLOT_REMAPPINGS = {
    "SearchCreativeWork": {
        "movie_name": "object_name",
        "movie_type": "object_type",
        "name": "object_name"
    },
    "SearchScreeningEvent": {
        "object_name": "movie_name",
        "object_type": "movie_type"
    },
    "BookRestaurant": {
        "served_dish": "cuisine",
        "location_name": "city"
    },
    "GetWeather": {
        "location_name": "city"
    }
}

# Pure carrier phrase prefixes to trim from entity names
CARRIER_PREFIXES = [
    r"^(?:are\s+)?there\s+any\s+shows\s+of\s+",
    r"^(?:are\s+)?there\s+any\s+screenings\s+of\s+",
    r"^(?:are\s+)?there\s+shows\s+of\s+",
    r"^shows\s+of\s+",
    r"^showtimes\s+for\s+",
    r"^tickets\s+for\s+",
    r"^find\s+me\s+",
    r"^look\s+up\s+",
    r"^search\s+for\s+",
    r"^find\s+"
]

KNOWN_OBJECT_TYPES = {
    "documentary": "documentary",
    "movie": "movie",
    "film": "movie",
    "show": "show",
    "tv show": "show",
    "book": "book",
    "novel": "book",
    "album": "album",
    "song": "song",
    "track": "track"
}

def clean_slot_value(slot_name, value):
    val = value.strip()
    if slot_name in ("movie_name", "object_name", "artist", "playlist", "restaurant_name"):
        for pattern in CARRIER_PREFIXES:
            val = re.sub(pattern, "", val, flags=re.IGNORECASE).strip()
    return val

def format_output(tokens, intent, bio_tags):
    """
    Merges BIO tags and tokens into a structured JSON slots dict,
    applies slot remapping, extracts object types, and trims carrier phrases.
    """
    raw_slots = {}
    current_slot_name = None
    current_slot_tokens = []
    
    def close_current_slot():
        nonlocal current_slot_name, current_slot_tokens
        if current_slot_name is not None and len(current_slot_tokens) > 0:
            slot_value = " ".join(current_slot_tokens)
            raw_slots[current_slot_name] = slot_value
        current_slot_name = None
        current_slot_tokens = []
        
    for token, tag in zip(tokens, bio_tags):
        if tag == "O":
            close_current_slot()
        elif tag.startswith("B-"):
            close_current_slot()
            current_slot_name = tag[2:]
            current_slot_tokens = [token]
        elif tag.startswith("I-"):
            entity_name = tag[2:]
            if current_slot_name == entity_name:
                current_slot_tokens.append(token)
            else:
                close_current_slot()
                current_slot_name = entity_name
                current_slot_tokens = [token]
        else:
            close_current_slot()
            
    close_current_slot()
    
    # ── Post-Processing & Remapping ──────────────────────────────────────────
    formatted_slots = {}
    allowed_slots = ALLOWED_SLOTS_PER_INTENT.get(intent, None)
    remappings = SLOT_REMAPPINGS.get(intent, {})
    
    # 1. Remap slot names
    remapped_slots = {}
    for s_name, s_val in raw_slots.items():
        target_name = remappings.get(s_name, s_name)
        remapped_slots[target_name] = s_val
        
    # 2. Extract embedded object_types and clean values
    for s_name, s_val in remapped_slots.items():
        # Exclude playlist_owner if it's just possessive 'my' / 'our'
        if intent == "AddToPlaylist" and s_name == "playlist_owner" and s_val.lower() in ("my", "our"):
            continue
            
        cleaned_val = clean_slot_value(s_name, s_val)
        
        # Smart splitting for media search intents
        if s_name in ("object_name", "movie_name", "object_type", "movie_type"):
            words = cleaned_val.split()
            if len(words) > 1:
                first_word_lower = words[0].lower()
                if first_word_lower in ("the", "a", "an") and len(words) > 2:
                    type_candidate = words[1].lower()
                    type_word_idx = 1
                else:
                    type_candidate = first_word_lower
                    type_word_idx = 0
                    
                if type_candidate in KNOWN_OBJECT_TYPES:
                    type_key = "object_type" if intent == "SearchCreativeWork" else "movie_type"
                    name_key = "object_name" if intent == "SearchCreativeWork" else "movie_name"
                    
                    formatted_slots[type_key] = KNOWN_OBJECT_TYPES[type_candidate]
                    remainder = " ".join(words[type_word_idx + 1:])
                    if remainder:
                        formatted_slots[name_key] = remainder
                    continue
                    
        if allowed_slots is None or s_name in allowed_slots:
            if cleaned_val:
                formatted_slots[s_name] = cleaned_val
                
    return {
        "intent": intent,
        "slots": formatted_slots
    }
