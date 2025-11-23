import React from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Brain, Shield, Zap, TrendingUp, ArrowRight } from 'lucide-react';

const Home: React.FC = () => {
    return (
        <div className="container mx-auto px-6 py-12">
            {/* Hero Section */}
            <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.6 }}
                className="text-center mb-20"
            >
                <h1 className="text-6xl font-bold mb-6 bg-gradient-to-r from-blue-600 via-indigo-600 to-purple-600 bg-clip-text text-transparent">
                    Early Diabetes Risk Prediction
                </h1>
                <p className="text-2xl text-gray-700 mb-8 max-w-3xl mx-auto">
                    Advanced prediction using Deep Belief Networks with explainable results
                </p>
                <Link to="/predict" className="btn-primary inline-flex items-center space-x-2">
                    <span>Start Prediction</span>
                    <ArrowRight className="w-5 h-5" />
                </Link>
            </motion.div>

            {/* Features */}
            <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6 mb-20">
                {[
                    {
                        icon: <Brain className="w-10 h-10" />,
                        title: 'Deep Learning',
                        description: 'Advanced DBN with attention mechanism for accurate predictions'
                    },
                    {
                        icon: <Shield className="w-10 h-10" />,
                        title: 'Explainable AI',
                        description: 'SHAP and attention weights show which factors matter most'
                    },
                    {
                        icon: <Zap className="w-10 h-10" />,
                        title: 'Instant Results',
                        description: 'Get risk assessment and personalized recommendations instantly'
                    },
                    {
                        icon: <TrendingUp className="w-10 h-10" />,
                        title: 'High Accuracy',
                        description: 'Trained on medical data with state-of-the-art performance'
                    }
                ].map((feature, idx) => (
                    <motion.div
                        key={idx}
                        initial={{ opacity: 0, y: 20 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.6, delay: idx * 0.1 }}
                        className="card hover:shadow-2xl transition-shadow duration-300"
                    >
                        <div className="text-blue-600 mb-4">{feature.icon}</div>
                        <h3 className="text-xl font-bold mb-2">{feature.title}</h3>
                        <p className="text-gray-600">{feature.description}</p>
                    </motion.div>
                ))}
            </div>

            {/* How It Works */}
            <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                transition={{ duration: 0.6, delay: 0.4 }}
                className="card max-w-4xl mx-auto"
            >
                <h2 className="text-3xl font-bold mb-6 text-center">How It Works</h2>
                <div className="space-y-4">
                    {[
                        { step: '1', title: 'Enter Information', desc: 'Provide basic health information and symptoms' },
                        { step: '2', title: 'AI Analysis', desc: 'Deep learning model analyzes patterns using RBM + Attention' },
                        { step: '3', title: 'Get Results', desc: 'Receive risk assessment with visual explanations' },
                        { step: '4', title: 'Take Action', desc: 'Follow personalized health recommendations' }
                    ].map((item) => (
                        <div key={item.step} className="flex items-start space-x-4">
                            <div className="flex-shrink-0 w-12 h-12 rounded-full bg-gradient-to-r from-blue-600 to-indigo-600 flex items-center justify-center text-white font-bold text-lg">
                                {item.step}
                            </div>
                            <div>
                                <h4 className="font-bold text-lg">{item.title}</h4>
                                <p className="text-gray-600">{item.desc}</p>
                            </div>
                        </div>
                    ))}
                </div>
            </motion.div>
        </div>
    );
};

export default Home;
