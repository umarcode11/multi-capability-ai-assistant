# %%
# ============================================================
# Multi-Capability AI Assistant
# Session 2 Project - Agentic AI Bootcamp (atomcamp)
# 
# Step 1: Initial Setup & API Connection Test
# This cell verifies that:
#   - The OpenAI library is installed
#   - The API key is loaded correctly from the .env file
#   - We can successfully call the GPT-4o-mini model
# ============================================================

# Import required libraries
from openai import OpenAI       
from dotenv import load_dotenv  
import os                       

# Load the API key from the .env file 
load_dotenv()

# Initialize the OpenAI client using the API key from .env
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Test the connection by sending a small request to the model
response = client.chat.completions.create(
    model="gpt-4o-mini",  # Affordable, fast model — good for student projects
    messages=[{"role": "user", "content": "Say hello in one word"}]
)

# Print the model's reply and confirm setup is working
print("Assistant says:", response.choices[0].message.content)
print("✅ Setup works!")

# %% [markdown]
# Let's build the tools first

# %%

# TOOL 1: Calculator

import json

def calculate(expression):
    try:
        return json.dumps({"result": eval(expression)})
    except:
        return json.dumps({"error": "Invalid expression"})

def web_search(query):
    results = {
        "ai trends": "Latest AI: Advanced reasoning, multimodal models",
        "technology": "Tech news: AI adoption accelerating",
        "email tips": "Email tips: Clear subject, concise content"
    }
    for keyword in results:
        if keyword in query.lower():
            return json.dumps({"results": results[keyword]})
    return json.dumps({"results": f"Info about {query}"})

def analyze_data(data_string, operation):
    try:
        data = json.loads(data_string)
    except:
        data = [float(x.strip()) for x in data_string.split(',')]
    if operation == "sum": result = sum(data)
    elif operation == "average": result = sum(data) / len(data)
    elif operation == "max": result = max(data)
    elif operation == "min": result = min(data)
    else: result = None
    return json.dumps({"result": result})

# Tool schemas
calculator_tool = {"type": "function", "function": {"name": "calculate", "description": "Do math", "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}
web_search_tool = {"type": "function", "function": {"name": "web_search", "description": "Search web", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
data_analyzer_tool = {"type": "function", "function": {"name": "analyze_data", "description": "Analyze data", "parameters": {"type": "object", "properties": {"data_string": {"type": "string"}, "operation": {"type": "string", "enum": ["sum", "average", "max", "min"]}}, "required": ["data_string", "operation"]}}}

print("✅ Tools loaded!")



# %% [markdown]
# Additional Tool: File Reader

# %%
# TOOL 4 (CUSTOM): File Reader
# Reads a text file and returns its content along with useful
# statistics (word count, line count, character count).
# Pairs nicely with the Summarizer — user can ask:
#   "Read sample.txt and summarize it"


def read_file(filename):
    """
    Read a text file and return its content with basic statistics.
    Supports .txt, .md, and other plain-text files.
    """
    try:
        # Open and read the file safely
        # 'r' = read mode, 'utf-8' = supports special characters
        with open(filename, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # Calculate useful statistics
        word_count = len(content.split())
        line_count = len(content.splitlines())
        char_count = len(content)
        
        # Limit content preview to first 1000 characters
        # (so the AI's context window isn't overwhelmed by huge files)
        preview = content[:1000]
        truncated = len(content) > 1000
        
        # Return the data as a JSON string
        return json.dumps({
            "filename": filename,
            "content": preview,
            "truncated": truncated,
            "statistics": {
                "word_count": word_count,
                "line_count": line_count,
                "character_count": char_count
            }
        })
    
    except FileNotFoundError:
        # Specific error when the file doesn't exist
        return json.dumps({
            "error": f"File '{filename}' not found. Make sure it's in the same folder as assistant.py"
        })
    
    except PermissionError:
        # Specific error when the file can't be opened
        return json.dumps({
            "error": f"No permission to read '{filename}'"
        })
    
    except UnicodeDecodeError:
        # Specific error for non-text files (e.g., binary, images)
        return json.dumps({
            "error": f"'{filename}' is not a readable text file"
        })
    
    except Exception as e:
        # Catch-all for any other errors
        return json.dumps({
            "error": f"Could not read file: {str(e)}"
        })

# Schema

file_reader_tool = {"type": "function", "function": {"name": "read_file", "description": "Read a text file", "parameters": {"type": "object", "properties": {"filename": {"type": "string"}}, "required": ["filename"]}}}

print("✅ File Reader tool loaded")

# %%
class EnhancedEmailWriter:
    """
    COMPLETE email writer that can research topics.
    """
    
    def __init__(self):
        self.tools = [web_search_tool]
        self.functions = {"web_search": web_search}
    
    def write(self, description, tone="professional"):
        print(f"\n📧 Writing email: {description}")
        print(f"   Tone: {tone}\n")
        
        system_prompt = f"""You are a professional email writer.
        Write in a {tone} tone.
        If you need current information, use web_search.
        Include subject, greeting, body, closing."""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Write email: {description}"}
        ]
        
        # First API call
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=self.tools
        )
        
        response_message = response.choices[0].message
        
        # Check if AI wants to research
        if response_message.tool_calls:
            messages.append(response_message)
            
            for tool_call in response_message.tool_calls:
                function_name = tool_call.function.name
                function_args = json.loads(tool_call.function.arguments)
                
                print(f"🔍 Researching: {function_args.get('query', 'N/A')}")
                
                result = self.functions[function_name](**function_args)
                
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })
            
            # Get final email with research
            final_response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages
            )
            
            return final_response.choices[0].message.content
        
        return response_message.content


print("✅ EnhancedEmailWriter class ready!")


# %%
class SmartSummarizer:
    """
    COMPLETE summarizer with detailed analytics.
    """
    
    def summarize(self, text, style="short"):
        print(f"\n📝 Summarizing ({style} style)...\n")
        
        # Analytics
        word_count = len(text.split())
        sentence_count = text.count('.') + text.count('!') + text.count('?')
        
        # Style instructions
        styles = {
            "short": "1-2 sentences",
            "medium": "A paragraph (3-4 sentences)",
            "detailed": "Multiple paragraphs"
        }
        
        # Get summary
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": f"Summarize as {styles.get(style, styles['short'])}"},
                {"role": "user", "content": f"Summarize:\n{text}"}
            ],
            temperature=0.3
        )
        
        summary = response.choices[0].message.content
        summary_words = len(summary.split())
        reduction = ((word_count - summary_words) / word_count * 100) if word_count else 0
        
        # Display
        print("=" * 70)
        print("📊 SUMMARY ANALYSIS")
        print("=" * 70)
        print(f"Original: {word_count} words, ~{sentence_count} sentences")
        print(f"Summary: {summary_words} words")
        print(f"Reduction: {reduction:.1f}%")
        print(f"Style: {style.title()}")
        print()
        print("-" * 70)
        print("SUMMARY")
        print("-" * 70)
        print(summary)
        print("-" * 70)
        
        return summary


print("✅ SmartSummarizer class ready!")

# %%
class MultiCapabilityAssistant:
    """
    COMPLETE multi-capability assistant.
    
    Features:
    - Chat with memory
    - Enhanced email writer (with research)
    - Smart summarizer (with analytics)
    - Calculator, web search, data analyzer, file reader tools
    """
    
    def __init__(self):
        # All 4 tools (including File Reader)
        self.tools = [calculator_tool, web_search_tool, data_analyzer_tool, file_reader_tool]
        self.functions = {
            "calculate": calculate,
            "web_search": web_search,
            "analyze_data": analyze_data,
            "read_file": read_file
        }
        
        # Sub-components
        self.email_writer = EnhancedEmailWriter()
        self.summarizer = SmartSummarizer()
        
        # Chat memory
        self.chat_history = []
        
        print("✅ Multi-Capability Assistant initialized!")
        print("   Capabilities: Chat, Email, Summarize")
        print("   Tools: Calculator, Web Search, Data Analyzer, File Reader\n")
    
    def route_request(self, request):
        """Decide which capability to use"""
        request_lower = request.lower()
        
        if any(word in request_lower for word in ['email', 'write to', 'compose']):
            return 'email'
        elif any(word in request_lower for word in ['summarize', 'summary']):
            return 'summarize'
        else:
            return 'chat'
    
    def process(self, request):
        """Process any request intelligently"""
        # Input validation
        if not request.strip():
            return "⚠️  Please enter something!"
        
        print(f"\n{'=' * 70}")
        print(f"📥 Request: {request}")
        print("=" * 70)
        
        capability = self.route_request(request)
        print(f"🎯 Using: {capability.upper()}\n")
        
        if capability == 'email':
            return self.email_writer.write(request)
        elif capability == 'summarize':
            # Extract the text to summarize
            text = request
            for keyword in ["summarize:", "summarize", "summary of"]:
                if text.lower().startswith(keyword):
                    text = text[len(keyword):].strip(": ").strip()
                    break
            return self.summarizer.summarize(text)
        else:
            return self.chat(request)
    
    def chat(self, user_message):
        """Chat with memory and tool support"""
        # Initialize with system message on first turn
        if not self.chat_history:
            self.chat_history.append({
                "role": "system",
                "content": (
                    "You are a friendly, helpful AI assistant. "
                    "You remember the conversation and can use tools "
                    "(calculator, web search, data analyzer, file reader) when helpful."
                )
            })
        
        # Add user message to memory
        self.chat_history.append({"role": "user", "content": user_message})
        
        # Loop for tool-calling (max 5 iterations to prevent infinite loops)
        for _ in range(5):
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=self.chat_history,
                tools=self.tools,
                tool_choice="auto"
            )
            
            message = response.choices[0].message
            self.chat_history.append(message)
            
            # If AI wants to use a tool
            if message.tool_calls:
                for tool_call in message.tool_calls:
                    function_name = tool_call.function.name
                    function_args = json.loads(tool_call.function.arguments)
                    
                    print(f"🔧 Using {function_name}...")
                    
                    try:
                        result = self.functions[function_name](**function_args)
                    except Exception as e:
                        result = json.dumps({"error": str(e)})
                    
                    self.chat_history.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result
                    })
            else:
                # No tool calls — final answer
                return message.content
        
        return "Sorry, I couldn't complete that request."
    
    def reset_chat(self):
        """Clear chat memory"""
        self.chat_history = []
        return "🔄 Chat memory cleared."


# Create the assistant
assistant = MultiCapabilityAssistant()

# %%
# Diagnostic check
print("Does assistant have chat_history?", hasattr(assistant, 'chat_history'))
print("Does assistant have chat method?", hasattr(assistant, 'chat'))
print("Does assistant have reset_chat method?", hasattr(assistant, 'reset_chat'))
print("Number of tools:", len(assistant.tools))
print("Tool names:", [t["function"]["name"] for t in assistant.tools])

# %%
# Create sample.txt with some content
with open('sample.txt', 'w', encoding='utf-8') as f:
    f.write("""Artificial intelligence has rapidly evolved over the past decade.
Modern AI systems can now perform tasks that once required human intelligence,
including image recognition, natural language understanding, and complex decision making.

Large language models in particular have shown remarkable abilities
in generating human-like text and reasoning through problems.

The field continues to advance rapidly with new breakthroughs every few months.""")

print("✅ sample.txt created successfully!")

# %%
"""
# ============================================================
# TEST CELL: Verify all 3 capabilities + 4 tools work
# ============================================================


# --- Reset chat memory before testing ---
assistant.reset_chat()

# --- Test 1: Calculator Tool ---
print("\n[TEST 1: Calculator Tool]")
print(assistant.process("What is 15% of 200?"))

# --- Test 2: Web Search Tool ---
print("\n[TEST 2: Web Search Tool]")
print(assistant.process("Search for AI trends"))

# --- Test 3: Data Analyzer Tool ---
print("\n[TEST 3: Data Analyzer Tool]")
print(assistant.process("Analyze these numbers: 10, 20, 30, 40, 50 — give me the average"))

# --- Test 4: File Reader Tool ---
print("\n[TEST 4: File Reader Tool]")
print(assistant.process("Read sample.txt"))

# --- Test 5: Email Writer Capability ---
print("\n[TEST 5: Email Writer Capability]")
print(assistant.process("Write an email to my manager about taking leave next week"))

# --- Test 6: Summarizer Capability ---
print("\n[TEST 6: Summarizer Capability]")
print(assistant.process("summarize: Artificial intelligence is transforming many industries. From healthcare to finance, AI is being used to automate tasks, improve decisions, and unlock new insights. Companies worldwide are investing heavily in AI talent and tools."))

# --- Test 7: Chat Memory ---
print("\n[TEST 7: Chat Memory — Part 1: Tell something]")
assistant.reset_chat()
print(assistant.process("My name is Umar and I live in Pakistan."))

print("\n[TEST 7: Chat Memory — Part 2: Recall]")
print(assistant.process("What is my name?"))

print("\n[TEST 7: Chat Memory — Part 3: Recall again]")
print(assistant.process("Which country do I live in?"))


print("ALL TESTS DONE")
"""

# %%
def chat_mode():
    """
    COMPLETE chat mode with all features:
    - Error handling
    - Input validation
    - Nice formatting
    - Multiple exit options
    - Routes to all capabilities (email/summarize/chat)
    """
    print("=" * 70)
    print("💬 CHAT MODE")
    print("=" * 70)
    print("Capabilities: Email, Summarize, Chat | Tools: Calculator, Search, Data, File Reader")
    print("Type 'help' for commands, 'quit' to exit.\n")
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'bye', 'q']:
            print("\n✨ Goodbye!\n")
            break
        
        if not user_input:
            print("⚠️  Please enter a message.\n")
            continue
        
        if user_input.lower() == 'help':
            print("""
📚 Try these:
   • "Write email about meeting tomorrow"
   • "Summarize: [your text]"
   • "What is 15% of 200?"
   • "Search for AI trends"
   • "Analyze: 10, 20, 30, 40, 50 - average"
   • "Read sample.txt"
   • Just chat — I remember!
""")
            continue
        
        if user_input.lower() == 'reset':
            print(assistant.reset_chat() + "\n")
            continue
        
        try:
            response = assistant.process(user_input)
            print(f"\n🤖 AI: {response}\n")
        except Exception as e:
            print(f"\n⚠️  Error: {str(e)}\n")

# Uncomment to run:
# chat_mode()

print("✅ Complete chat mode ready!")

# %%
if __name__ == "__main__":
    chat_mode()


