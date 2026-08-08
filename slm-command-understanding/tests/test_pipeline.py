import os
import sys
import unittest

# Ensure we can import from src/
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from json_formatter import format_output

class TestJSONFormatter(unittest.TestCase):
    def test_play_music(self):
        tokens = ["play", "a", "song", "by", "adele"]
        bio_tags = ["O", "O", "B-music_item", "O", "B-artist"]
        intent = "PlayMusic"
        
        expected = {
            "intent": "PlayMusic",
            "slots": {
                "music_item": "song",
                "artist": "adele"
            }
        }
        self.assertEqual(format_output(tokens, intent, bio_tags), expected)
        
    def test_add_to_playlist(self):
        tokens = ["add", "this", "track", "to", "my", "workout", "playlist"]
        bio_tags = ["O", "O", "B-music_item", "O", "O", "B-playlist", "O"]
        intent = "AddToPlaylist"
        
        expected = {
            "intent": "AddToPlaylist",
            "slots": {
                "music_item": "track",
                "playlist": "workout"
            }
        }
        self.assertEqual(format_output(tokens, intent, bio_tags), expected)

    def test_get_weather(self):
        tokens = ["what's", "the", "weather", "in", "mumbai", "this", "weekend"]
        bio_tags = ["O", "O", "O", "O", "B-city", "B-timeRange", "I-timeRange"]
        intent = "GetWeather"
        
        expected = {
            "intent": "GetWeather",
            "slots": {
                "city": "mumbai",
                "timeRange": "this weekend"
            }
        }
        self.assertEqual(format_output(tokens, intent, bio_tags), expected)

    def test_book_restaurant(self):
        tokens = ["book", "a", "table", "for", "two", "at", "an", "italian", "place", "tomorrow", "at", "8", "pm"]
        bio_tags = [
            "O", "O", "O", "O", "B-party_size_number", "O", "O", 
            "B-restaurant_type", "I-restaurant_type", "B-timeRange", 
            "I-timeRange", "I-timeRange", "I-timeRange"
        ]
        intent = "BookRestaurant"
        
        expected = {
            "intent": "BookRestaurant",
            "slots": {
                "party_size_number": "two",
                "restaurant_type": "italian place",
                "timeRange": "tomorrow at 8 pm"
            }
        }
        self.assertEqual(format_output(tokens, intent, bio_tags), expected)

    def test_rate_book(self):
        tokens = ["rate", "the", "book", "Sapiens", "five", "stars"]
        bio_tags = ["O", "O", "B-object_type", "B-object_name", "B-rating_value", "I-rating_value"]
        intent = "RateBook"
        
        expected = {
            "intent": "RateBook",
            "slots": {
                "object_type": "book",
                "object_name": "Sapiens",
                "rating_value": "five stars"
            }
        }
        self.assertEqual(format_output(tokens, intent, bio_tags), expected)

if __name__ == "__main__":
    unittest.main()
