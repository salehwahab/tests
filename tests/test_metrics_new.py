
import unittest
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics import extract_label_only, canonicalize_output, exact_match

class TestMetricsNew(unittest.TestCase):
    def test_extract_label_only(self):
        labels = ["World", "Sports", "Business", "Sci/Tech"]
        
        # Exact match
        self.assertEqual(extract_label_only("World", labels), "World")
        
        # Case insensitive match - logic returns the label from the valid_labels list
        self.assertEqual(extract_label_only("sports", labels), "Sports") 
        
        # Prefix match
        self.assertEqual(extract_label_only("World - This is news", labels), "World")
        self.assertEqual(extract_label_only("Business: Market crash", labels), "Business")
        
        # Word extraction
        self.assertEqual(extract_label_only("The category is Sports.", labels), "Sports")
        self.assertEqual(extract_label_only("Label: Sci/Tech", labels), "Sci/Tech")
        
        # No match
        self.assertEqual(extract_label_only("Politics is boring", labels), "Politics is boring")

    def test_canonicalize_output(self):
        config = {
            "extract_label": True,
            "valid_labels": ["Yes", "No"],
            "strip_explanation": True,
            "normalize_whitespace": True
        }
        
        # Check extraction
        self.assertEqual(canonicalize_output("Yes, I think so.", config), "Yes")
        
        # Check stripping explanation (without extraction configured)
        config2 = {"strip_explanation": True}
        self.assertEqual(canonicalize_output("Output\nExplanation line 2", config2), "Output")
        
        # Check whitespace
        config3 = {"normalize_whitespace": True}
        self.assertEqual(canonicalize_output("  A   B  ", config3), "A B")

    def test_exact_match_integration(self):
        ref = "World"
        pred = "The answer is World because..."
        
        # Without extraction
        result = exact_match(pred, ref, extract_label=False)
        self.assertFalse(result.matched)
        
        # With extraction
        result = exact_match(pred, ref, extract_label=True, valid_labels=["World", "Sports"])
        self.assertTrue(result.matched)
        
        # With explanation stripping
        pred_lines = "World\nThis is explanation."
        result = exact_match(pred_lines, ref, strip_explanation=True)
        self.assertTrue(result.matched)

if __name__ == "__main__":
    unittest.main()
