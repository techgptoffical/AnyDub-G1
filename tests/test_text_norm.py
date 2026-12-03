import unittest

from text_norm import asr_to_sentence, tts_clauses


class NumberNormalisationTests(unittest.TestCase):
    CASES = {
        "TAKE EXIT SEVENTEEN NOT SEVENTY": "Take exit 17 not 70",
        # Live GTA V ASR output; the old summing parser produced 21.
        "EIGHTEEN THREE WHATS GOING ON": "18 3 whats going on",
        "TWENTY THREE PEOPLE": "23 people",
        "ONE OF THEM HAS TWO HUNDRED AND FIFTY DOLLARS": "One of them has 250 dollars",
        "I NEED FIVE THOUSAND TWO HUNDRED": "I need 5200",
        "NO ONE CAME": "No one came",
        "ROOM TWO HUNDRED FIVE": "Room 205",
        "NINE ONE ONE": "9 1 1",
        "THREE FOUR": "3 4",
    }

    def test_spelled_numbers_become_exact_digits(self):
        for spoken, expected in self.CASES.items():
            with self.subTest(spoken=spoken):
                self.assertEqual(asr_to_sentence(spoken), expected)


class ClauseSplitTests(unittest.TestCase):
    def test_short_line_stays_whole(self):
        self.assertEqual(tts_clauses("पुल के पास मेरा इंतज़ार करना।"), ["पुल के पास मेरा इंतज़ार करना।"])

    def test_long_line_splits_at_sentences_without_losing_text(self):
        line = "मीरा, सात बजे पुल के पास मिलना। दूसरा रास्ता बंद है।"
        parts = tts_clauses(line)
        self.assertEqual(parts, ["मीरा, सात बजे पुल के पास मिलना।", "दूसरा रास्ता बंद है।"])
        self.assertEqual(" ".join(parts), line)

    def test_long_first_sentence_splits_at_comma(self):
        line = "अगर आज रात हमने उसे नहीं रोका, तो पूरा शहर जल जाएगा और कोई भी हमें माफ़ नहीं करेगा।"
        parts = tts_clauses(line)
        self.assertEqual(len(parts), 2)
        self.assertEqual(" ".join(parts), line)


if __name__ == "__main__":
    unittest.main()
