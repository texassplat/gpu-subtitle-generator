# Contributing to GPU Subtitle Generator

Thank you for your interest in contributing! This guide will help you get started.

## Development Setup

### 1. Fork and Clone
```bash
# Fork the repository on GitHub, then clone your fork
git clone https://github.com/texassplat/gpu-subtitle-generator.git
cd gpu-subtitle-generator

# Add upstream remote
git remote add upstream https://github.com/texassplat/gpu-subtitle-generator.git
```

### 2. Development Environment
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate    # Windows

# Install in development mode
pip install -e .
pip install -r requirements-dev.txt  # When we add dev dependencies
```

### 3. Verify Setup
```bash
python check_cuda.py
```

## Making Changes

### 1. Create Feature Branch
```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/issue-description
```

### 2. Development Guidelines

#### Code Style
- Use Python 3.8+ features
- Follow PEP 8 style guide
- Add docstrings to all functions
- Include type hints where helpful
- Keep functions focused and modular

#### Example Function:
```python
def process_video(video_path: str, model_size: str = "medium") -> bool:
    """
    Process a single video file to generate subtitles.
    
    Args:
        video_path: Path to input video file
        model_size: Whisper model size to use
        
    Returns:
        True if successful, False otherwise
        
    Raises:
        FileNotFoundError: If video file doesn't exist
        RuntimeError: If transcription fails
    """
    # Implementation here
    pass
```

#### Comments
- Add comments for complex logic
- Explain WHY, not just WHAT
- Include performance notes for critical sections
- Document any GPU/CUDA specific requirements

### 3. Testing

#### Manual Testing
```bash
# Test single file processing
./transcribe.sh "test_video.mp4" tiny

# Test batch processing
./batch_transcribe.sh "/test/directory" small

# Test GPU detection
python check_cuda.py
```

#### Test Scenarios
Please test your changes with:
- Different video formats (MKV, MP4, AVI)
- Different model sizes (tiny, small, medium, large)
- Edge cases (corrupted files, empty directories)
- Both GPU and CPU-only systems (if possible)

### 4. Documentation

Update documentation when you:
- Add new features
- Change existing behavior
- Add new dependencies
- Modify installation process

Files to update:
- `README.md` - Main project documentation
- `INSTALL.md` - Installation instructions
- Docstrings in Python files
- Comments in shell scripts

## Submitting Changes

### 1. Pre-submission Checklist
- [ ] Code follows style guidelines
- [ ] All functions have docstrings
- [ ] Manual testing completed
- [ ] Documentation updated
- [ ] No sensitive data in commits
- [ ] Commit messages are descriptive

### 2. Commit Messages
Use clear, descriptive commit messages:

```bash
# Good
git commit -m "Add support for WebM video format"
git commit -m "Fix cuDNN path detection in virtual environments"
git commit -m "Improve batch processing error handling"

# Less helpful
git commit -m "Fixed bug"
git commit -m "Updates"
git commit -m "Changes"
```

### 3. Pull Request Process

1. **Update your branch:**
   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

2. **Push changes:**
   ```bash
   git push origin feature/your-feature-name
   ```

3. **Create Pull Request:**
   - Use descriptive title
   - Explain what changes you made and why
   - Reference any related issues
   - Include testing information

4. **PR Template:**
   ```markdown
   ## Description
   Brief description of changes
   
   ## Changes Made
   - Added feature X
   - Fixed issue Y
   - Improved performance of Z
   
   ## Testing
   - [ ] Tested on GPU system
   - [ ] Tested with different video formats
   - [ ] Tested batch processing
   
   ## Related Issues
   Closes #123
   ```

## Areas for Contribution

### High Priority
- **Windows compatibility** - Ensure all scripts work on Windows
- **Error handling** - Improve error messages and recovery
- **Performance optimization** - Speed improvements
- **Documentation** - Examples, tutorials, troubleshooting

### Medium Priority
- **Additional video formats** - Support for more formats
- **Subtitle formats** - Support for VTT, ASS, etc.
- **Configuration options** - More customization
- **Logging system** - Better debugging information

### Advanced Features
- **Multi-language support** - Auto-detect and specify languages
- **Subtitle translation** - Translate existing subtitles
- **Quality metrics** - Measure transcription accuracy
- **Web interface** - Browser-based GUI

## Code Review Process

### What Reviewers Look For
- Code quality and style
- Performance implications
- GPU/memory usage
- Error handling
- Documentation completeness
- Backward compatibility

### Review Timeline
- Initial review within 3-5 days
- Follow-up reviews within 1-2 days
- Maintainers may request changes or improvements

## Getting Help

### Development Questions
- Create an issue with "question" label
- Join discussions in existing issues
- Check documentation first

### Bug Reports
Include:
- System information (GPU, OS, Python version)
- Output of `python check_cuda.py`
- Complete error message
- Minimal reproduction steps

### Feature Requests
Include:
- Clear description of desired functionality
- Use cases and benefits
- Possible implementation approaches

## Community Guidelines

### Be Respectful
- Use inclusive language
- Be patient with newcomers
- Provide constructive feedback
- Help others learn

### Quality Standards
- Prioritize user experience
- Maintain performance
- Keep security in mind
- Write maintainable code

Thank you for contributing to GPU Subtitle Generator! 🚀