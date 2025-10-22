import { useState } from 'react'
import Chat from './components/Chat'
import './App.css'

function App() {
  return (
    <div className="app">
      <header className="app-header">
        <h1>RAG</h1>
        <p>Collection trained on 40 PDFs about NATO doctrine.</p>
      </header>
      <main className="app-main">
        <Chat />
      </main>
    </div>
  )
}

export default App
