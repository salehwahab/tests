
import unittest
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.student_info import StudentModelInfo

class TestStudentInfo(unittest.TestCase):
    def test_detection(self):
        # Gemma 2B
        spec = {"model_id": "google/gemma-2-2b-it"}
        info = StudentModelInfo.from_model_spec(spec)
        self.assertEqual(info.model_family, "gemma")
        self.assertEqual(info.parameter_scale, "small")
        self.assertIn("tendency to be overly verbose", info.known_weaknesses)
        
        # Llama 8B
        spec = {"model_id": "meta-llama/Llama-3.1-8B-Instruct"}
        info = StudentModelInfo.from_model_spec(spec)
        self.assertEqual(info.model_family, "llama")
        self.assertEqual(info.parameter_scale, "medium")
        
        # TinyLlama 1.1B
        spec = {"model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0"}
        info = StudentModelInfo.from_model_spec(spec)
        self.assertEqual(info.model_family, "llama") # ID contains llama
        self.assertEqual(info.parameter_scale, "tiny")
        self.assertIn("maintaining complex contexts", info.known_weaknesses)
        
    def test_context_format(self):
        info = StudentModelInfo(
            model_family="test",
            parameter_scale="medium",
            known_weaknesses=["weakness1"],
            model_id="test/model-7b"
        )
        context = info.to_teacher_context()
        self.assertIn("STUDENT MODEL PROFILE", context)
        self.assertIn("weakness1", context)

if __name__ == "__main__":
    unittest.main()
