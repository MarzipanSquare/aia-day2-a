#!/usr/bin/env python3
"""
Enhanced RAG Agent with Conversation Memory
────────────────────────────────────────────────────────────────────
Combines RAG best practices with agent-specific capabilities

This implementation demonstrates:
1. TRUE RAG: Retrieve → Augment → Generate pattern
2. Conversation memory and context awareness
3. Follow-up question detection
4. Smart response caching
5. Agent-like conversational behavior
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import requests
from collections import deque

# ChromaDB imports for vector database
from chromadb import PersistentClient
from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE

# For LLM interaction
from openai import OpenAI

# ANSI color codes for terminal output
BLUE = "\033[94m"
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
MAGENTA = "\033[95m"
RESET = "\033[0m"
BOLD = "\033[1m"

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("rag-agent")

# ═══════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════

# ChromaDB settings
CHROMA_PATH = Path("./chroma_db")  # Where the vector database is stored
COLLECTION_NAME = "pdf_documents"   # Collection name from index_pdfs.py

# Ollama settings for LLM
OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
OLLAMA_TIMEOUT = 180

# Agent memory settings
MAX_CONVERSATION_HISTORY = 3  # Remember last 3 exchanges

# OpenAI client for Ollama (compatible API)
client = OpenAI(
    base_url='http://localhost:11434/v1',
    api_key='ollama',  # dummy key for Ollama
    timeout=OLLAMA_TIMEOUT
)

# ═══════════════════════════════════════════════════════════════════
# RAG Agent Class with Memory
# ═══════════════════════════════════════════════════════════════════

class RAGAgent:
    """Enhanced RAG Agent with conversation memory and follow-up detection"""

    def __init__(self, chroma_path: Path = CHROMA_PATH, collection_name: str = COLLECTION_NAME):
        """
        Initialize the RAG Agent with memory

        Parameters:
        -----------
        chroma_path : Path
            Path to the ChromaDB directory
        collection_name : str
            Name of the collection to use
        """
        self.chroma_path = chroma_path
        self.collection_name = collection_name
        self.chroma_client = None
        self.collection = None

        # Agent memory components
        self.conversation_history = deque(maxlen=MAX_CONVERSATION_HISTORY)
        self.last_sources = []  # Remember sources from last query
        self.query_cache = {}   # Cache recent queries and results

        self.connect_to_database()

    def connect_to_database(self):
        """Connect to the existing ChromaDB persistent database"""
        logger.info(f"Connecting to ChromaDB at {self.chroma_path}...")

        # Check if database exists
        if not self.chroma_path.exists():
            logger.error(f"Database not found at {self.chroma_path.resolve()}")
            logger.error("Please run 'python tools/index_pdfs.py' first to create the database.")
            raise FileNotFoundError(f"ChromaDB not found at {self.chroma_path}")

        # Connect using PersistentClient (reads from disk)
        self.chroma_client = PersistentClient(
            path=str(self.chroma_path),
            settings=Settings(),
            tenant=DEFAULT_TENANT,
            database=DEFAULT_DATABASE,
        )

        try:
            # Get existing collection
            self.collection = self.chroma_client.get_collection(name=self.collection_name)

            # Verify collection has data
            collection_data = self.collection.get()
            total_chunks = len(collection_data.get("documents", []))

            logger.info(f"Successfully connected to collection '{self.collection_name}'")
            logger.info(f"Collection contains {total_chunks} indexed chunks")

        except Exception as e:
            logger.error(f"Failed to access collection '{self.collection_name}': {e}")
            logger.error("Make sure you've run 'python tools/index_pdfs.py' to create the index.")
            raise

    def detect_follow_up(self, query: str) -> bool:
        """
        Detect if the query is a follow-up to previous conversation

        Parameters:
        -----------
        query : str
            The user's query

        Returns:
        --------
        bool
            True if this appears to be a follow-up question
        """
        follow_up_indicators = [
            "tell me more", "more about", "what about", "how about",
            "also", "additionally", "furthermore", "and the",
            "what else", "anything else", "can you explain",
            "that", "this", "it", "they", "them",
            "the same", "similar", "related"
        ]

        query_lower = query.lower()

        # Check for follow-up indicators in any query
        for indicator in follow_up_indicators:
            if indicator in query_lower:
                return True

        # Check if query references something not fully specified
        if query_lower.startswith(("what about", "how about", "and the", "also")):
            return True

        return False

    def get_conversation_context(self) -> str:
        """
        Get formatted conversation history for context

        Returns:
        --------
        str
            Formatted conversation history
        """
        if not self.conversation_history:
            return ""

        context = "\n--- Previous Conversation ---\n"
        for i, (q, a) in enumerate(self.conversation_history, 1):
            # Truncate long answers for context
            answer_preview = a[:200] + "..." if len(a) > 200 else a
            context += f"Q{i}: {q}\n"
            context += f"A{i}: {answer_preview}\n\n"
        return context

    def retrieve(self, query: str, max_results: int = 3) -> List[Dict]:
        """
        STEP 1: RETRIEVE - Find relevant chunks from vector database

        Parameters:
        -----------
        query : str
            The search query
        max_results : int
            Maximum number of chunks to retrieve

        Returns:
        --------
        List[Dict]
            List of relevant chunks with metadata
        """
        # Check cache first
        cache_key = f"{query}:{max_results}"
        if cache_key in self.query_cache:
            print(f"{MAGENTA}[AGENT MEMORY] Using cached results for similar query{RESET}")
            return self.query_cache[cache_key]

        try:
            logger.info(f"[RETRIEVE] Searching for: '{query}'")

            # Query ChromaDB using semantic search
            results = self.collection.query(
                query_texts=[query],
                n_results=max_results,
                include=["documents", "metadatas", "distances"]
            )

            # Format results
            retrieved_chunks = []

            if results['documents'] and len(results['documents'][0]) > 0:
                for i in range(len(results['documents'][0])):
                    document = results['documents'][0][i]
                    metadata = results['metadatas'][0][i]
                    distance = results['distances'][0][i]

                    # Convert distance to score (lower distance = higher score)
                    score = 1.0 / (1.0 + distance)

                    retrieved_chunks.append({
                        "content": document,
                        "source": metadata.get('source', 'unknown'),
                        "page": metadata.get('page', 'unknown'),
                        "type": metadata.get('type', 'text'),
                        "score": score
                    })

                    print(f"{CYAN}  Found: {metadata.get('source')} (page {metadata.get('page')}) - Score: {score:.3f}{RESET}")

            # Cache the results
            self.query_cache[cache_key] = retrieved_chunks

            # Keep cache size manageable
            if len(self.query_cache) > 10:
                # Remove oldest cached item
                self.query_cache.pop(next(iter(self.query_cache)))

            return retrieved_chunks

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return []

    def build_prompt(self, query: str, context_chunks: List[Dict], include_conversation: bool = False) -> str:
        """
        STEP 2: AUGMENT - Build a prompt with retrieved context and conversation history

        Parameters:
        -----------
        query : str
            User's original question
        context_chunks : List[Dict]
            Retrieved chunks from vector database
        include_conversation : bool
            Whether to include conversation history

        Returns:
        --------
        str
            Augmented prompt for the LLM
        """
        logger.info("[AUGMENT] Building prompt with context...")

        # Build context section
        context_text = ""
        for i, chunk in enumerate(context_chunks, 1):
            context_text += f"\n--- Context {i} (Source: {chunk['source']}, Page: {chunk['page']}) ---\n"
            context_text += chunk['content']
            context_text += "\n"

        # Add conversation history if this is a follow-up
        conversation_context = ""
        if include_conversation and self.conversation_history:
            conversation_context = self.get_conversation_context()

        # Build full prompt
        prompt = f"""You are a helpful assistant answering questions based on the provided documentation.
{conversation_context}
CONTEXT FROM DOCUMENTATION:
{context_text}

USER QUESTION:
{query}

INSTRUCTIONS:
- Answer based ONLY on the context provided above
- Be specific and detailed in your response
- Cite which document and page the information comes from when relevant
- Only use phrases like "As we discussed earlier" if there is actual Previous Conversation history shown above - do NOT use this phrase when referencing the Context sections from documentation
- If the context doesn't contain enough information to fully answer the question, say so clearly
- Provide practical, actionable information when applicable

ANSWER:"""

        return prompt

    def generate(self, prompt: str) -> str:
        """
        STEP 3: GENERATE - Get answer from LLM

        Parameters:
        -----------
        prompt : str
            The augmented prompt with context

        Returns:
        --------
        str
            Generated answer from the LLM
        """
        logger.info("[GENERATE] Querying Llama 3.2 via Ollama...")

        try:
            # Use Ollama API for generation
            payload = {
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,  # Lower for more focused answers
                    "top_p": 0.9,
                    "max_tokens": 500
                }
            }

            response = requests.post(
                OLLAMA_API_URL,
                json=payload,
                timeout=60
            )

            if response.status_code == 200:
                result = response.json()
                answer = result.get('response', '').strip()
                logger.info("[GENERATE] Answer generated successfully")
                return answer
            else:
                error_msg = f"Ollama API error: {response.status_code}"
                logger.error(error_msg)
                return f"Error: Failed to get response from Ollama"

        except requests.exceptions.ConnectionError:
            error_msg = "Could not connect to Ollama. Make sure Ollama is running: ollama serve"
            logger.error(error_msg)
            return f"Error: {error_msg}"
        except Exception as e:
            error_msg = f"Generation failed: {e}"
            logger.error(error_msg)
            return f"Error: {error_msg}"

    def query(self, question: str, max_context_chunks: int = 3) -> Dict:
        """
        Complete RAG pipeline with memory: Retrieve → Augment → Generate

        Parameters:
        -----------
        question : str
            User's question
        max_context_chunks : int
            How many chunks to retrieve as context

        Returns:
        --------
        Dict
            Answer and metadata
        """
        # Check if this is a follow-up question
        is_follow_up = self.detect_follow_up(question) and self.conversation_history
        print(question)
        print(is_follow_up)
        print(self.conversation_history)

        if is_follow_up:
            print(f"{MAGENTA}[AGENT MEMORY] Detected follow-up question - including conversation context{RESET}")

        print(f"\n{BOLD}{BLUE}{'='*60}{RESET}")
        print(f"{BOLD}{BLUE}RAG Query: {question}{RESET}")
        if is_follow_up:
            print(f"{MAGENTA}(Follow-up to previous discussion){RESET}")
        print(f"{BOLD}{BLUE}{'='*60}{RESET}\n")

        # STEP 1: RETRIEVE
        # For follow-up questions, augment the search query with context from previous question
        search_query = question
        if is_follow_up:
            # Get the most recent question to provide context for retrieval
            prev_question, _ = self.conversation_history[-1]
            search_query = f"{prev_question} {question}"
            print(f"{MAGENTA}[AGENT MEMORY] Enhanced search: '{search_query}'{RESET}")

        context_chunks = self.retrieve(search_query, max_results=max_context_chunks)

        if not context_chunks:
            answer = "I couldn't find any relevant information in the documentation."
            # Still save to history even if no results
            self.conversation_history.append((question, answer))
            return {
                "answer": answer,
                "sources": []
            }

        # STEP 2: AUGMENT
        prompt = self.build_prompt(question, context_chunks, include_conversation=is_follow_up)

        # STEP 3: GENERATE
        answer = self.generate(prompt)

        # Save to conversation history
        self.conversation_history.append((question, answer))
        self.last_sources = context_chunks

        # Prepare response with sources
        response = {
            "answer": answer,
            "sources": [
                {
                    "source": chunk['source'],
                    "page": chunk['page'],
                    "score": chunk['score']
                }
                for chunk in context_chunks
            ]
        }

        return response

    def get_statistics(self) -> Dict:
        """Get statistics about the knowledge base and agent state"""
        try:
            collection_data = self.collection.get()
            total_docs = len(collection_data.get("documents", []))
            metadatas = collection_data.get("metadatas", [])

            # Count by source
            sources = {}
            content_types = {"text": 0, "table": 0}

            for meta in metadatas:
                source = meta.get("source", "unknown")
                sources[source] = sources.get(source, 0) + 1

                content_type = meta.get("type", "text")
                if content_type in content_types:
                    content_types[content_type] += 1

            return {
                "total_chunks": total_docs,
                "sources": sources,
                "content_types": content_types,
                "database_path": str(self.chroma_path.resolve()),
                "collection_name": self.collection_name,
                "conversation_length": len(self.conversation_history),
                "cached_queries": len(self.query_cache)
            }
        except Exception as e:
            logger.error(f"Failed to get statistics: {e}")
            return {}

    def clear_memory(self):
        """Clear conversation history and cache"""
        self.conversation_history.clear()
        self.query_cache.clear()
        self.last_sources = []
        print(f"{GREEN}[AGENT] Memory cleared{RESET}")

# ═══════════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════════

def check_ollama_status():
    """Check if Ollama is running and the model is available"""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            print(f"{GREEN}✅ Ollama is running{RESET}")

            models = response.json().get('models', [])
            model_names = [m.get('name', '') for m in models]
            if OLLAMA_MODEL in model_names or any(OLLAMA_MODEL in name for name in model_names):
                print(f"{GREEN}✅ Model '{OLLAMA_MODEL}' is available{RESET}")
                return True
            else:
                print(f"{YELLOW}⚠️  Model '{OLLAMA_MODEL}' not found. Run: ollama pull {OLLAMA_MODEL}{RESET}")
                return False
        else:
            print(f"{YELLOW}⚠️  Ollama not responding properly{RESET}")
            return False
    except:
        print(f"{RED}❌ Ollama not running. Start with: ollama serve{RESET}")
        print(f"   Then pull model: ollama pull {OLLAMA_MODEL}")
        return False

# ═══════════════════════════════════════════════════════════════════
# Main Interactive Loop
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"{BOLD}{CYAN}{'='*60}{RESET}")
    print(f"{BOLD}{CYAN}Enhanced RAG Agent with Conversation Memory{RESET}")
    print(f"{BOLD}{CYAN}Using ChromaDB + Llama 3.2 (Ollama){RESET}")
    print(f"{BOLD}{CYAN}{'='*60}{RESET}")

    try:
        # Initialize RAG system
        print(f"\n{YELLOW}Initializing RAG agent with memory...{RESET}")
        rag = RAGAgent()

        # Display statistics
        stats = rag.get_statistics()
        print(f"\n{GREEN}Knowledge Base Statistics:{RESET}")
        print(f"  Total Chunks: {stats.get('total_chunks', 0)}")
        print(f"  Database: {stats.get('database_path', 'N/A')}")

        print(f"\n  {CYAN}Content Types:{RESET}")
        for content_type, count in stats.get('content_types', {}).items():
            print(f"    • {content_type}: {count}")

        print(f"\n  {CYAN}Source Documents:{RESET}")
        for source, count in stats.get('sources', {}).items():
            print(f"    • {source}: {count} chunks")

        print(f"\n  {MAGENTA}Agent Memory Status:{RESET}")
        print(f"    • Conversation history: {stats.get('conversation_length', 0)} exchanges")
        print(f"    • Cached queries: {stats.get('cached_queries', 0)}")

        # Check Ollama
        print(f"\n{YELLOW}Checking Ollama connection...{RESET}")
        if not check_ollama_status():
            print(f"\n{RED}Warning: Ollama may not be properly configured{RESET}")

        # Suggested queries
        print(f"\n{BOLD}{GREEN}{'='*60}{RESET}")
        print(f"{BOLD}{GREEN}Example Questions (try follow-ups!):{RESET}")
        print(f"{BOLD}{GREEN}{'='*60}{RESET}")
        print("  • How can I return a product?")
        print("    → Follow with: 'Tell me more about the timeframe'")
        print("  • What are the shipping costs?")
        print("    → Follow with: 'What about international?'")
        print("  • How do I reset my password?")
        print("    → Follow with: 'What if that doesn't work?'")
        print(f"\n{MAGENTA}Special commands:{RESET}")
        print("  • 'clear' - Clear conversation memory")
        print("  • 'exit' - Quit the agent")
        print(f"{BOLD}{GREEN}{'='*60}{RESET}")

        # Interactive loop
        print(f"\n{CYAN}Ask your question (or 'exit' to quit):{RESET}")

        while True:
            # Get user input
            user_input = input(f"\n{BOLD}User:{RESET} ")

            if user_input.lower() in ['exit', 'quit', 'q']:
                print(f"\n{GREEN}Goodbye!{RESET}")
                if rag.conversation_history:
                    print(f"{MAGENTA}[AGENT] Processed {len(rag.conversation_history)} queries this session{RESET}")
                break

            if user_input.lower() == 'clear':
                rag.clear_memory()
                continue

            if not user_input.strip():
                continue

            # Process query
            result = rag.query(user_input, max_context_chunks=3)

            # Display answer
            print(f"\n{BOLD}{GREEN}{'='*60}{RESET}")
            print(f"{BOLD}{GREEN}ANSWER:{RESET}")
            print(f"{BOLD}{GREEN}{'='*60}{RESET}")
            print(f"{BLUE}{result['answer']}{RESET}")

            # Display sources
            if result['sources']:
                print(f"\n{BOLD}{CYAN}{'─'*60}{RESET}")
                print(f"{BOLD}{CYAN}SOURCES:{RESET}")
                print(f"{BOLD}{CYAN}{'─'*60}{RESET}")
                for i, source in enumerate(result['sources'], 1):
                    print(f"  [{i}] {source['source']} (Page {source['page']}) - Relevance: {source['score']:.3f}")

            # Show memory status if conversation is building
            if len(rag.conversation_history) > 1:
                print(f"\n{MAGENTA}[Memory: {len(rag.conversation_history)} exchanges, {len(rag.query_cache)} cached queries]{RESET}")

    except KeyboardInterrupt:
        print(f"\n\n{YELLOW}Interrupted. Goodbye!{RESET}")
    except Exception as e:
        print(f"\n{RED}❌ Error: {e}{RESET}")
        print(f"\n{YELLOW}Make sure to:{RESET}")
        print("  1. Run: python tools/index_pdfs.py")
        print("  2. Start Ollama: ollama serve")
        print("  3. Pull model: ollama pull llama3.2:1b")
