"""
RAG tool
NOTICE:
- In this benchmark, using the RAG tool in this file is not mandatory.
- The users are ENCOURAGED to develop their own RAG tools or agents for better performance.
"""
import os
import time
import tempfile
import shutil
import uuid
from typing import Dict, Any, Optional
from pathlib import Path
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from .base_tool import BaseTool


def load_docs(rag_directory: str):
    """Load documents"""
    if not os.path.exists(rag_directory):
        return []
    
    loader = DirectoryLoader(
        rag_directory,
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True
    )
    documents = loader.load()
    return documents


def split_docs(documents, chunk_size: int = 1000, chunk_overlap: int = 200):
    """Split documents"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    splits = text_splitter.split_documents(documents)
    return splits


def format_docs(docs):
    """Format documents"""
    return "\n\n".join(doc.page_content for doc in docs)


class _FallbackChain:
    """Simple object with invoke method for fallback responses."""
    def __init__(self, message: str):
        self.message = message
    
    def invoke(self, query: str) -> str:
        return f"{self.message}\nQuery: {query}"


def _build_fallback_chain(message: str):
    """Return a fallback chain compatible with Runnable interface."""
    return _FallbackChain(message)


def generate_rag_chain_search_and_answer(
    rag_directory: str,
    model_name: str = "gpt-4o",
    temperature: float = 0.0,
    max_retries: int = 3,
    retry_delay: float = 1.0,
):
    """
    Generate RAG chain
    
    Args:
        rag_directory: RAG document directory
        model_name: Model name
        temperature: Temperature parameter
        max_retries: Maximum number of retries for ChromaDB initialization
        retry_delay: Delay between retries (seconds)
        
    Returns:
        RAG chain (or fallback chain if initialization fails)
    """
    documents = load_docs(rag_directory)
    if not documents:
        # If no documents, return a simple chain, return the prompt information
        def no_docs_chain(query: str) -> str:
            return f"No related documents found. Please check the document directory: {rag_directory}"
        return no_docs_chain
    
    split = split_docs(documents)
    embedding = OpenAIEmbeddings()

    prompt = PromptTemplate.from_template(
        "Use the following pieces of context to answer the question at the end. "
        "If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\n"
        "Context: {context}\n\nQuestion: {question}\n\nAnswer:"
    )
    
    llm = ChatOpenAI(model_name=model_name, temperature=temperature)
    
    # Use temporary directory instead of in-memory storage to avoid ChromaDB tenant connection issues
    # Create a unique temporary directory for this RAG instance
    temp_dir = None
    vectorstore = None
    last_error = None
    
    for attempt in range(max_retries):
        try:
            # Create a unique temporary directory for ChromaDB
            temp_dir = tempfile.mkdtemp(prefix=f"chroma_rag_{uuid.uuid4().hex[:8]}_")
            
            vectorstore = Chroma.from_documents(
                documents=split,
                embedding=embedding,
                persist_directory=temp_dir
            )
            break
        except Exception as err:
            last_error = err
            # Clean up failed temp directory
            if temp_dir and os.path.exists(temp_dir):
                try:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                except Exception:
                    pass
                temp_dir = None
            
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (attempt + 1))
            else:
                message = (
                    "RAG backend is temporarily unavailable due to an internal error "
                    f"({str(err)}). Please rely on domain instructions or other tools."
                )
                return _build_fallback_chain(message)
    
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 2})
    
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    # Attach temp_dir to the chain for cleanup purposes
    # We'll store it in a way that can be accessed later
    rag_chain._temp_dir = temp_dir
    rag_chain._vectorstore = vectorstore
    
    return rag_chain


class RAGTool(BaseTool):
    """
    RAG tool interface
    
    For retrieval-augmented generation, answer questions based on the document library
    """
    
    def __init__(self, rag_directory: str = "./docs", model_name: str = "gpt-4o", temperature: float = 0.0):
        """
        Initialize RAG tool
        
        Args:
            rag_directory: RAG document directory path
            model_name: Model name used
            temperature: Temperature parameter
        """
        super().__init__(
            name="search_and_answer",
            description="Retrieve information from the document library and answer questions based on the query. Used to obtain knowledge and operation guides related to optical network operation and maintenance."
        )
        self.rag_directory = rag_directory
        self.model_name = model_name
        self.temperature = temperature
        self._rag_chain = None
    
    def _get_rag_chain(self):
        """Get or create RAG chain (lazy loading)"""
        if self._rag_chain is None:
            chain_result = generate_rag_chain_search_and_answer(
                self.rag_directory,
                self.model_name,
                self.temperature
            )
            self._rag_chain = chain_result
            
            # Store temp_dir reference for cleanup
            if hasattr(chain_result, '_temp_dir'):
                self._temp_dir = chain_result._temp_dir
        return self._rag_chain
    
    def _cleanup_temp_directory(self):
        """Clean up temporary ChromaDB directory if it exists"""
        temp_dir = None
        # Try to get temp_dir from chain
        if self._rag_chain and hasattr(self._rag_chain, '_temp_dir'):
            temp_dir = self._rag_chain._temp_dir
        elif hasattr(self, '_temp_dir'):
            temp_dir = self._temp_dir
        
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir, ignore_errors=True)
            except Exception:
                pass
    
    def _execute(self, query: str, **kwargs) -> str:
        """
        Execute RAG query
        
        Args:
            query: Query question
            **kwargs: Other parameters
            
        Returns:
            Answer based on document retrieval
        """
        attempt = 0
        max_retries = 3
        last_error = None
        while attempt < max_retries:
            rag_chain = self._get_rag_chain()
            try:
                result = rag_chain.invoke(query)
                return result
            except Exception as err:
                last_error = err
                attempt += 1
                # Reset chain for next attempt in case the vector store is corrupted
                self._rag_chain = None
                if attempt < max_retries:
                    time.sleep(5 * attempt)
                else:
                    break
        return (
            "RAG query error after multiple retries. The retrieval backend may be unavailable. "
            f"Error detail: {str(last_error)}. Please continue using other tools or internal knowledge."
        )
    
    def to_langchain_tool(self):
        """Convert to LangChain tool"""
        tool_instance = self
        
        @tool
        def search_and_answer(query: str) -> str:
            """Search information and provide an answer based on the query from the document library.

            Args:
                query (str): The query about what information is needed, such as optical network operation procedures, key parameters, etc.

            Returns:
                str: The answer based on the searched information from the document library.
            """
            return tool_instance._execute(query=query)

        return search_and_answer
