"""
Shared pytest fixtures for the test suite.

This module contains common fixtures that can be used across all test modules.
"""

import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, Generator
from unittest.mock import Mock, MagicMock
import pytest


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """
    Create a temporary directory for testing.
    
    Yields:
        Path: A temporary directory path that is automatically cleaned up after the test.
    """
    temp_path = Path(tempfile.mkdtemp())
    try:
        yield temp_path
    finally:
        shutil.rmtree(temp_path)


@pytest.fixture
def temp_file(temp_dir: Path) -> Generator[Path, None, None]:
    """
    Create a temporary file for testing.
    
    Args:
        temp_dir: Temporary directory fixture.
        
    Yields:
        Path: A temporary file path within the temp directory.
    """
    temp_file_path = temp_dir / "test_file.txt"
    temp_file_path.touch()
    yield temp_file_path


@pytest.fixture
def sample_config() -> Dict[str, Any]:
    """
    Provide a sample configuration dictionary for testing.
    
    Returns:
        Dict[str, Any]: A sample configuration with common test values.
    """
    return {
        "model_name": "test-model",
        "batch_size": 32,
        "learning_rate": 0.001,
        "epochs": 10,
        "output_dir": "/tmp/test_output",
        "logging_level": "INFO",
        "seed": 42
    }


@pytest.fixture
def mock_model():
    """
    Create a mock model object for testing.
    
    Returns:
        Mock: A mock object representing a model with common methods.
    """
    model = Mock()
    model.train = Mock()
    model.eval = Mock()
    model.forward = Mock(return_value={"loss": 0.5, "logits": Mock()})
    model.save_pretrained = Mock()
    model.load_state_dict = Mock()
    return model


@pytest.fixture
def mock_tokenizer():
    """
    Create a mock tokenizer object for testing.
    
    Returns:
        Mock: A mock tokenizer with common methods and attributes.
    """
    tokenizer = Mock()
    tokenizer.encode = Mock(return_value=[101, 2023, 2003, 1037, 3231, 102])
    tokenizer.decode = Mock(return_value="this is a test")
    tokenizer.vocab_size = 30522
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 102
    tokenizer.bos_token_id = 101
    return tokenizer


@pytest.fixture
def sample_text_data():
    """
    Provide sample text data for testing.
    
    Returns:
        List[str]: A list of sample text strings.
    """
    return [
        "This is a sample text for testing.",
        "Another example sentence for validation.",
        "Machine learning models need diverse training data.",
        "Natural language processing is a fascinating field.",
        "Testing ensures code quality and reliability."
    ]


@pytest.fixture
def mock_dataset():
    """
    Create a mock dataset object for testing.
    
    Returns:
        Mock: A mock dataset with typical PyTorch dataset interface.
    """
    dataset = Mock()
    dataset.__len__ = Mock(return_value=100)
    dataset.__getitem__ = Mock(return_value={
        "input_ids": [101, 2023, 2003, 1037, 3231, 102],
        "attention_mask": [1, 1, 1, 1, 1, 1],
        "labels": [0, 1, 0, 1, 0, 1]
    })
    return dataset


@pytest.fixture
def mock_dataloader():
    """
    Create a mock dataloader for testing.
    
    Returns:
        Mock: A mock dataloader that yields sample batches.
    """
    dataloader = Mock()
    batch = {
        "input_ids": [[101, 2023, 2003, 1037, 3231, 102]],
        "attention_mask": [[1, 1, 1, 1, 1, 1]],
        "labels": [[0, 1, 0, 1, 0, 1]]
    }
    dataloader.__iter__ = Mock(return_value=iter([batch, batch, batch]))
    dataloader.__len__ = Mock(return_value=3)
    return dataloader


@pytest.fixture
def mock_optimizer():
    """
    Create a mock optimizer for testing.
    
    Returns:
        Mock: A mock optimizer with common methods.
    """
    optimizer = Mock()
    optimizer.step = Mock()
    optimizer.zero_grad = Mock()
    optimizer.state_dict = Mock(return_value={})
    optimizer.load_state_dict = Mock()
    return optimizer


@pytest.fixture
def mock_scheduler():
    """
    Create a mock learning rate scheduler for testing.
    
    Returns:
        Mock: A mock scheduler with common methods.
    """
    scheduler = Mock()
    scheduler.step = Mock()
    scheduler.get_last_lr = Mock(return_value=[0.001])
    scheduler.state_dict = Mock(return_value={})
    scheduler.load_state_dict = Mock()
    return scheduler


@pytest.fixture(autouse=True)
def reset_random_state():
    """
    Reset random state before each test to ensure reproducibility.
    
    This fixture runs automatically for every test.
    """
    import random
    import numpy as np
    
    random.seed(42)
    np.random.seed(42)
    
    # Set PyTorch seed if available
    try:
        import torch
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
            torch.cuda.manual_seed_all(42)
    except ImportError:
        pass
    
    # Set TensorFlow seed if available
    try:
        import tensorflow as tf
        tf.random.set_seed(42)
    except ImportError:
        pass


@pytest.fixture
def capture_logs(caplog):
    """
    Capture and return log messages for testing.
    
    Args:
        caplog: pytest's log capture fixture.
        
    Returns:
        caplog: The log capture object for assertions.
    """
    return caplog


# Mark configuration for different test categories
def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "unit: mark test as a unit test"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as an integration test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )