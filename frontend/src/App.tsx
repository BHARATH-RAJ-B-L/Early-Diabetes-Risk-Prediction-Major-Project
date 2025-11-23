import React from 'react';
import { BrowserRouter as Router, Routes, Route, Link } from 'react-router-dom';
import { Activity } from 'lucide-react';
import Home from './pages/Home';
import Predict from './pages/Predict';
import Results from './pages/Results';
import About from './pages/About';
import './index.css';

function App() {
    return (
        <Router>
            <div className="min-h-screen">
                {/* Navigation */}
                <nav className="glass sticky top-0 z-50">
                    <div className="container mx-auto px-6 py-4">
                        <div className="flex items-center justify-between">
                            <Link to="/" className="flex items-center space-x-2">
                                <Activity className="w-8 h-8 text-blue-600" />
                                <span className="text-2xl font-bold bg-gradient-to-r from-blue-600 to-indigo-600 bg-clip-text text-transparent">
                                    Diabetes
                                </span>
                            </Link>
                            <div className="flex space-x-6">
                                <Link to="/" className="text-gray-700 hover:text-blue-600 font-medium transition">Home</Link>
                                <Link to="/predict" className="text-gray-700 hover:text-blue-600 font-medium transition">Predict</Link>
                                <Link to="/about" className="text-gray-700 hover:text-blue-600 font-medium transition">About</Link>
                            </div>
                        </div>
                    </div>
                </nav>

                {/* Routes */}
                <Routes>
                    <Route path="/" element={<Home />} />
                    <Route path="/predict" element={<Predict />} />
                    <Route path="/results" element={<Results />} />
                    <Route path="/about" element={<About />} />
                </Routes>

                {/* Footer */}
                <footer className="mt-20 py-8 glass">
                    <div className="container mx-auto px-6 text-center text-gray-600">
                        <p className="mb-2">© 2025 Diabetes - Advanced Diabetes Risk Prediction</p>
                        <p className="text-sm text-red-600 font-medium">
                            ⚠️ For Research Purposes Only - Not Medical Advice
                        </p>
                    </div>
                </footer>
            </div>
        </Router>
    );
}

export default App;
