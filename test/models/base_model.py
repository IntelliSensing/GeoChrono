# Base model class for Remote Sensing Temporal Analysis Benchmark

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_loader import Sample


class BaseModel(ABC):
    """Abstract base class for all models."""

    def __init__(self, model_name: str, config: Dict[str, Any]):
        """
        Initialize the model.

        Args:
            model_name: Name identifier for the model
            config: Configuration dictionary
        """
        self.model_name = model_name
        self.config = config
        self.model = None
        self.processor = None

    @abstractmethod
    def load(self) -> None:
        """Load the model and processor."""
        pass

    @abstractmethod
    def generate(
        self,
        sample: Sample,
        max_new_tokens: Optional[int] = None
    ) -> str:
        """
        Generate a response for a single sample.

        Args:
            sample: The evaluation sample
            max_new_tokens: Maximum number of new tokens to generate

        Returns:
            Generated text response
        """
        pass

    def batch_generate(
        self,
        samples: List[Sample],
        max_new_tokens: Optional[int] = None
    ) -> List[str]:
        """
        Generate responses for a batch of samples.

        Default implementation processes one by one.
        Override this method for more efficient batch processing.

        Args:
            samples: List of evaluation samples
            max_new_tokens: Maximum number of new tokens to generate

        Returns:
            List of generated text responses
        """
        return [self.generate(sample, max_new_tokens) for sample in samples]

    def unload(self) -> None:
        """Unload the model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None

        # Try to free GPU memory
        try:
            import torch
            torch.cuda.empty_cache()
        except:
            pass

    def __enter__(self):
        """Context manager entry."""
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.unload()
        return False
