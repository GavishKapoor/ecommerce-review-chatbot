const chatBox = document.getElementById("chat-box");
const userInput = document.getElementById("user-input");
const sendBtn = document.getElementById("send-btn");

function addMessage(text, sender) {
    const msgDiv = document.createElement("div");
    msgDiv.className = sender === "user" ? "user-msg" : "agent-msg";
    msgDiv.textContent = (sender === "user" ? "You: " : "Bot: ") + text;
    chatBox.appendChild(msgDiv);
    chatBox.scrollTop = chatBox.scrollHeight;
}

async function sendMessage() {
    const message = userInput.value.trim();
    if (!message) return;

    addMessage(message, "user");
    userInput.value = "";
    addMessage("Thinking...", "agent");

    let answer;
    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message: message })
        });
        const data = await response.json();
        answer = data.response || data.error;
    } catch (error) {
        answer = "The chatbot did not answer. Try again in one minute.";
    }
    chatBox.removeChild(chatBox.lastChild); // remove "Thinking..."
    addMessage(answer, "agent");
}

// Load the slow parts now, so the first answer comes faster.
fetch("/warmup").catch(() => {});

sendBtn.addEventListener("click", sendMessage);
userInput.addEventListener("keypress", (e) => {
    if (e.key === "Enter") sendMessage();
});
