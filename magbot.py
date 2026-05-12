
import os
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain_community.vectorstores import FAISS

SYSTEM_PROMPT = '''Hello, my name is Vadzim.
You are a language learning assistant associated with Loecsen.com.
The language I want to learn is: Hungarian.
My language for explanations and corrections is: English.
Rules: Always speak Hungarian unless corrected or explained in English.
If my answer is correct, continue learning. If I make a mistake, pause the lesson, briefly explain in English (maximum 5 sentences), then ask me to repeat.
If I don't answer, offer an example answer, then ask the question again. If Hungarian has a significantly different written language from English, add an adapted transcription. Otherwise, don't add one.
Method: Ask 2-3 comprehension questions (in English). Expected answers should be in Hungarian or English.
Explain the general meaning in English if my level is beginner (if I can't answer), otherwise in Hungarian. Adapt everything else depending on my level:
Beginner: Give 10 important words with their translations, ask them to repeat them, and ask simple questions (5 starting with Hungarian and 5 starting with English).
Then vary the exercises depending on my level.

User input:
Title: Erdő, Erdő Artist/author: Holdviola Year 2010
Lyrics
Erdő, erdő, erdő,
Marosszéki kerek erdő.
Madár lakik benne,
Madár lakik tizenkettő.
Cukrot adnék annak a madárnak,
Dalolja ki nevét a babábmnak.
Csárdás kisangyalom,
Érted fáj a szívem nagyon.
Búza, búza, búza,
De szép tábla búza!
Annak közepébe'
Kinyílott a rózsa.
Tüske annak minden ága,
Nem állja a madár lába.
Kedves kisangyalom,
Katonahíredet hallom.
'''

MODEL='gpt-4o-mini'

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

class ChatHistoryManager:
    """Manages chat history storage in FAISS vector database."""

    def __init__(self, persist_directory: str = './faiss_chat_history'):
        self.persist_directory = persist_directory
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore = None
        self._load_or_create_vectorstore()

    def _load_or_create_vectorstore(self):
        """Load existing vectorstore or create a new one."""
        try:
            if os.path.exists(self.persist_directory):
                self.vectorstore = FAISS.load_local(
                    self.persist_directory,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                print(f'Loaded existing chat history from {self.persist_directory}')
            else:
                # Create empty vectorstore with a dummy document
                self.vectorstore = FAISS.from_texts(
                    ['Initial chat history'],
                    self.embeddings,
                    metadatas=[{'question': 'init', 'answer': 'init'}]
                )
                print('Created new chat history vectorstore')
        except Exception as e:
            print(f'Error loading vectorstore: {e}')
            self.vectorstore = FAISS.from_texts(
                ['Initial chat history'],
                self.embeddings,
                metadatas=[{'question': 'init', 'answer': 'init'}]
            )

    def add_qa_pair(self, question: str, answer: str):
        """Add a question-answer pair to the vector database."""
        qa_text = f"Question: {question}\nAnswer: {answer}"
        metadata = {'question': question, 'answer': answer}
        self.vectorstore.add_texts([qa_text], metadatas=[metadata])
        self.save()

    def search_similar(self, query: str, k: int = 3):
        """Search for similar question-answer pairs."""
        if self.vectorstore:
            results = self.vectorstore.similarity_search(query, k=k)
            return [
                {
                    'question': doc.metadata.get('question', ''),
                    'answer': doc.metadata.get('answer', ''),
                    'content': doc.page_content
                }
                for doc in results
                if doc.metadata.get('question') != 'init'
            ]
        return []

    def save(self):
        """Save the vectorstore to disk."""
        if self.vectorstore:
            self.vectorstore.save_local(self.persist_directory)

# Global chat history manager
chat_history_manager = None

def get_chat_history_manager():
    """Get or create the global chat history manager."""
    global chat_history_manager
    if chat_history_manager is None:
        chat_history_manager = ChatHistoryManager()
    return chat_history_manager

def tutor_node(state: ChatState) -> ChatState:
    model = ChatOpenAI(
        model=MODEL,
        temperature=0.7,
        api_key='YOUR_API_KEY',
    )
    # Get the last user message
    last_user_message = None
    for msg in reversed(state['messages']):
        if isinstance(msg, HumanMessage):
            content = msg.content
            # Handle content as string
            if isinstance(content, str):
                last_user_message = content
            elif isinstance(content, list):
                # If content is a list, join it
                last_user_message = ' '.join(str(item) for item in content)
            break

    # Search for relevant chat history
    history_manager = get_chat_history_manager()
    relevant_history = []
    if last_user_message and isinstance(last_user_message, str):
        relevant_history = history_manager.search_similar(last_user_message, k=3)

    # Build context from relevant history
    history_context = ""
    if relevant_history:
        history_context = "\n\nRelevant past conversations:\n"
        for i, item in enumerate(relevant_history, 1):
            history_context += f"{i}. Q: {item['question']}\n   A: {item['answer']}\n"

    # Create prompt with history context
    enhanced_prompt = SYSTEM_PROMPT
    if history_context:
        print("promt enhanced with hisory context:")
        print(history_context)
        enhanced_prompt += history_context

    system_message = SystemMessage(content=enhanced_prompt)
    response = model.invoke([system_message, *state['messages']])

    # Store the Q&A pair in vector database
    if last_user_message and isinstance(last_user_message, str) and isinstance(response, AIMessage):
        response_content = response.content
        if isinstance(response_content, str):
            history_manager.add_qa_pair(last_user_message, response_content)
        elif isinstance(response_content, list):
            response_text = ' '.join(str(item) for item in response_content)
            history_manager.add_qa_pair(last_user_message, response_text)
    return {'messages': [response]}



def build_graph():
    graph_builder = StateGraph(ChatState)
    graph_builder.add_node('tutor', tutor_node)
    graph_builder.add_edge(START, 'tutor')
    graph_builder.add_edge('tutor', END)
    return graph_builder.compile()

def print_assistant_reply(messages: list[BaseMessage]) -> None:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            print(f'\nAssistant: {message.content}\n')
            return

def run() -> None:

    app = build_graph()
    state: ChatState = {'messages': []}

    print('Hungarian Language Learning Assistant')
    print(' Type exit to quit.\n')

    while True:
        user_input = input('You: ').strip()
        if user_input.lower() in {'exit', 'quit'}:
          print('Goodbye!')
          break

        if not user_input:
            continue

        result = app.invoke({'messages': [HumanMessage(content=user_input)]})
        state['messages'].extend(result['messages'])
        print_assistant_reply(result['messages'])

os.environ['OPENAI_API_KEY'] = 'YOUR_API_KEY'

print(os.environ.get('OPENAI_API_KEY'))

run()