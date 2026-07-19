import torch
import time
import sys
import random
from tokenizer import Tokenizer
from model import MiniLLM

with open('dataset/train.txt', 'r', encoding='utf-8') as f:
    text = f.read()

tokenizer = Tokenizer()
tokenizer.fit(text)

model = MiniLLM(tokenizer.vocab_size)
try:
    model.load_state_dict(torch.load('checkpoint/mini-llm.pt'))
    print("Model loaded successfully!")
except FileNotFoundError:
    print("No trained model found. Please run train.py first.")
    sys.exit(1)
model.eval()

def parse_text_to_dict(text):
    data_map = {}
    lines = text.split('\n')
    for line in lines:
        if ':' in line:
            key, value = line.split(':', 1)
            data_map[key.strip().lower()] = value.strip()
    return data_map

data_map = parse_text_to_dict(text)

greetings = {
    "hi": [
        "Hello! I'm Cypher, your TMC assistant. What can I do for you?",
        "Hello! How can I help you find out about TMC?",
    ],
    "hello": [
        "Hello! I'm Cypher. How can I assist you with TMC information today?",
        "Hello! I am Cypher, your TMC AI assistant. How can I help you?",
    ],
    "good morning": [
        "Good morning! Hope you're having a great day! How can I help with TMC?",
        "Good morning! What would you like to learn about Trinidad Municipal College today?",
    ],
    "good afternoon": [
        "Good afternoon! How can I assist you with TMC today?",
    ],
    "good evening": [
        "Good evening! What can I help you with regarding TMC?",
    ],
    "how are you": [
        "I'm functioning perfectly! What would you like to know about TMC?",
    ],
    "thanks": [
        "You're welcome! Is there anything else you'd like to know about TMC?",
        "My pleasure! Feel free to ask more questions about Trinidad Municipal College.",
    ],
    "bye": [
        "Goodbye! It was nice chatting with you! Come back anytime!",
        "Take care! Feel free to ask more about TMC whenever you need!",
        "Bye for now! Remember, I'm always here to help with TMC questions!",
    ],
}

def typewriter_effect(text, speed=0.03):
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(speed)
    print()

def detect_greeting(user_input):
    input_lower = user_input.lower().strip()
    words = input_lower.split()
    
    if any(word in ['hi', 'hello', 'hey', 'howdy'] for word in words):
        return random.choice(greetings['hi'] + greetings['hello'])
    
    elif any(word in ['morning'] for word in words) and 'good' in words:
        return random.choice(greetings['good morning'])
    
    elif any(word in ['afternoon'] for word in words) and 'good' in words:
        return random.choice(greetings['good afternoon'])
    
    elif any(word in ['evening'] for word in words) and 'good' in words:
        return random.choice(greetings['good evening'])
    
    elif any(phrase in input_lower for phrase in ['how are you', 'how are u', 'how do you do']):
        return random.choice(greetings['how are you'])
    
    elif any(word in ['thanks', 'thank', 'salamat'] for word in words):
        return random.choice(greetings['thanks'])
    
    elif any(word in ['bye', 'goodbye', 'cya'] for word in words):
        return random.choice(greetings['bye'])
    
    return None

def auto_trace_answer(user_input):
    input_lower = user_input.lower().strip()
    
    abbreviations_text = data_map.get('abbreviations', '')
    known_abbreviations = ['ab', 'beed', 'bsed', 'bsit', 'bsoa', 'bscrim', 'nc-ii']
    
    matched_abbr = None
    for abbr in known_abbreviations:
        if abbr in input_lower:
            matched_abbr = abbr
            break
    
    if matched_abbr:
        lines = abbreviations_text.split('.')
        for line in lines:
            if matched_abbr.upper() in line.strip().upper() or matched_abbr.lower() in line.strip().lower():
                return line.strip() + '.'
        return abbreviations_text
    
    if 'stands for' in input_lower or 'stand for' in input_lower:
        words = input_lower.split()
        for word in words:
            if word in known_abbreviations:
                for line in abbreviations_text.split('.'):
                    if word.upper() in line.strip().upper():
                        return line.strip() + '.'
        return abbreviations_text
    
    if 'creator' in input_lower or \
       'created' in input_lower or \
       'made' in input_lower or \
       'developed' in input_lower or \
       'programmed' in input_lower or \
       'built' in input_lower or \
       'designed' in input_lower or \
       'cajes' in input_lower:
        return data_map.get('creator', "Creator not found in the text file.")
    
    if 'name' in input_lower or \
       'cypher' in input_lower or \
       'who are you' in input_lower or \
       'who is this' in input_lower or \
       'what is your name' in input_lower or \
       'who am i talking to' in input_lower or \
       'introduce yourself' in input_lower:
        return data_map.get('name', "Name not found in the text file.")
    
    
    if 'courses' in input_lower or 'course offered' in input_lower or 'offer' in input_lower:
        return data_map.get('courses', "Courses not found in the text file.")
    
    if 'history' in input_lower or 'established' in input_lower or 'founded' in input_lower or 'origin' in input_lower:
        return data_map.get('history', "History not found in the text file.")
    
    if 'building' in input_lower or 'main building' in input_lower or 'heritage' in input_lower:
        return data_map.get('building', "Building information not found in the text file.")

    if 'tmc' in input_lower and 'stands' not in input_lower:
        return data_map.get('tmc', "TMC not found in the text file.")
    
    if 'vision' in input_lower:
        return data_map.get('vision', "Vision not found in the text file.")
    
    if 'mission' in input_lower:
        return data_map.get('mission', "Mission not found in the text file.")
    
    if 'philosophy' in input_lower:
        return data_map.get('philosophy', "Philosophy not found in the text file.")
    
    if 'slogan' in input_lower:
        return data_map.get('slogan', "Slogan not found in the text file.")
    
    if 'goal' in input_lower:
        return data_map.get('goal', "Goal not found in the text file.")
    
    if 'instructor' in input_lower or 'sir mark' in input_lower or 'dacoylo' in input_lower:
        return data_map.get('instructor', "Instructor not found in the text file.")
    
    if 'trinidad' in input_lower or 'municipal' in input_lower or 'college' in input_lower:
        return data_map.get('tmc', "TMC information not found.")
    
    return None

def generate_response(model, tokenizer, seed_text, max_len=200, temperature=0.8):
    model.eval()
    input_ids = tokenizer.encode(seed_text)
    input_tensor = torch.tensor([input_ids])
    hidden = model.init_hidden(1)
    
    generated = input_ids.copy()
    stop_headers = ["VISION :", "MISSION :", "GOAL :", "PHILOSOPHY :", "SLOGAN :", 
                   "CREATOR :", "NAME :", "INSTRUCTOR :", "HISTORY :", "BUILDING :", 
                   "COURSES :", "ABBREVIATIONS :"]
    
    for _ in range(max_len):
        output, hidden = model(input_tensor, hidden)
        logits = output[-1] / temperature
        probs = torch.softmax(logits, dim=-1)
        next_idx = torch.multinomial(probs, 1).item()
        
        generated.append(next_idx)
        input_tensor = torch.tensor([generated[-1:]]).unsqueeze(0)
        
        if len(generated) > 30:
            text_so_far = tokenizer.decode(generated)
            for header in stop_headers:
                if header in text_so_far:
                    idx = text_so_far.find(header)
                    if idx > 0:
                        generated = tokenizer.encode(text_so_far[:idx].strip())
                    return tokenizer.decode(generated)
            
            last_10 = tokenizer.decode(generated[-10:])
            if '.\n' in last_10 or '.\r\n' in last_10:
                break
    
    return tokenizer.decode(generated)

print("\n")
print(" Cypher - TMC AI Assistant")
print(" Ask me about TMC's vision, mission, history, courses, and more!")
print(" Type 'exit' to quit.\n")

while True:
    user_input = input("\n You: ")
    
    if user_input.lower() in ['exit', 'quit', 'bye', 'goodbye']:
        print(" Cypher: ", end="", flush=True)
        time.sleep(0.3)
        farewell = random.choice(greetings['bye'])
        typewriter_effect(farewell, speed=0.02)
        break
    
    if not user_input.strip():
        print(" Cypher: ", end="", flush=True)
        typewriter_effect("Please type something! I'm here to help with TMC questions.", speed=0.03)
        continue
    
    print(" Cypher: ", end="", flush=True)
    time.sleep(0.3)
    
    greeting_response = detect_greeting(user_input)
    if greeting_response:
        typewriter_effect(greeting_response, speed=0.03)
        continue
    
    topic_response = auto_trace_answer(user_input)
    if topic_response:
        typewriter_effect(topic_response, speed=0.02)
        continue
    
    try:
        seed = user_input[-30:] if len(user_input) > 30 else user_input
        generated_text = generate_response(model, tokenizer, seed, max_len=100, temperature=0.8)
        if len(generated_text) > len(seed):
            response = generated_text[len(seed):].strip()
            if response:
                typewriter_effect(f"I'm not sure about that, but here's what I can generate:\n{response}", speed=0.02)
            else:
                typewriter_effect("I don't know that topic. Try asking about TMC's vision, mission, history, or courses.", speed=0.02)
        else:
            typewriter_effect("I don't know that topic. Try asking about TMC's vision, mission, history, or courses.", speed=0.02)
    except Exception as e:
        typewriter_effect("I'm having trouble generating a response. Try asking about TMC's vision, mission, history, or courses.", speed=0.02)