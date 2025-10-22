import { useState, useRef, useEffect } from 'react'
import Message from './Message'
import SourceCitation from './SourceCitation'
import './Chat.css'

const API_URL = '/api'

function Chat() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [sources, setSources] = useState([])
  const messagesEndRef = useRef(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages])

  const sendMessage = async (e) => {
    e.preventDefault()

    if (!input.trim() || loading) return

    const userMessage = {
      role: 'user',
      content: input,
      timestamp: new Date().toISOString()
    }

    setMessages(prev => [...prev, userMessage])
    setInput('')
    setLoading(true)
    setSources([])

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          message: input,
          top_k: 5,
          include_sources: true
        })
      })

      if (!response.ok) {
        throw new Error('Failed to get response')
      }

      const data = await response.json()

      const assistantMessage = {
        role: 'assistant',
        content: data.answer,
        timestamp: new Date().toISOString()
      }

      setMessages(prev => [...prev, assistantMessage])

      if (data.sources && data.sources.length > 0) {
        setSources(data.sources)
      }

    } catch (error) {
      console.error('Error:', error)

      const errorMessage = {
        role: 'assistant',
        content: 'Sorry, I encountered an error. Please try again.',
        timestamp: new Date().toISOString()
      }

      setMessages(prev => [...prev, errorMessage])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="chat-container">
      <div className="messages-container">
        {messages.length === 0 && (
          <div className="welcome-message">
            <p>Ask me about NATO military doctrine, operations, procedures, and more.</p>
            <div className="example-questions">
              <p>Example questions:</p>
              <ul>
                <li>What are NATO's strategic commands?</li>
                <li>Explain NATO's force protection procedures</li>
                <li>What is the role of Allied Command Operations?</li>
              </ul>
            </div>
          </div>
        )}

        {messages.map((message, index) => (
          <Message key={index} message={message} />
        ))}

        {loading && (
          <div className="loading-indicator">
            <div className="loading-spinner"></div>
            <span>Thinking...</span>
          </div>
        )}

        {sources.length > 0 && (
          <div className="sources-section">
            <h3>Sources</h3>
            {sources.map((source, index) => (
              <SourceCitation key={index} source={source} />
            ))}
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      <form className="input-form" onSubmit={sendMessage}>
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question about NATO doctrine..."
          disabled={loading}
          className="message-input"
        />
        <button type="submit" disabled={loading || !input.trim()} className="send-button">
          Send
        </button>
      </form>
    </div>
  )
}

export default Chat
