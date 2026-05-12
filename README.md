
# Language Learning Assistant

An AI-powered hungarian language learning assistant built with LangChain and LangGraph that helps users practice vocabulary, grammar, pronunciation, reading, and conversation skills. The assistant uses OpenAI's GPT models and maintains conversation history using FAISS vector storage for contextual learning.

## Features

- 🤖 **AI-Powered Tutoring**: Uses OpenAI's GPT models for intelligent language assistance
- 💬 **Interactive Conversations**: Engage in natural language practice sessions
- 📚 **Context-Aware Responses**: Leverages past conversations using vector similarity search
- 🔄 **Persistent Chat History**: Stores Q&A pairs in FAISS vector database for long-term learning
- 🎯 **Adaptive Learning**: Adjusts to learner's level with encouraging and clear feedback
- 📊 **Graph Visualization**: Generates visual representation of the conversation flow

## Prerequisites


- Python 3.8 or higher
- OpenAI API key

## Installation

1. **Clone or download this repository**

2. **Install required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up your OpenAI API key**:
   
   **Linux/macOS**:
   ```bash
   export OPENAI_API_KEY='your-api-key-here'
   ```
   
   **Windows (PowerShell)**:
   ```powershell
   $env:OPENAI_API_KEY='your-api-key-here'
   ```
   
   **Windows (Command Prompt)**:
   ```cmd
   set OPENAI_API_KEY=your-api-key-here
   ```

4. **(Optional) Set custom OpenAI model**:
   ```bash
   export OPENAI_MODEL='gpt-4o-mini'  # Default model
   ```

