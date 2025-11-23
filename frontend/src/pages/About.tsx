import React from 'react';
import { motion } from 'framer-motion';
import { Brain, Database, LineChart, Shield } from 'lucide-react';

const About: React.FC = () => {
    return (
        <div className="container mx-auto px-6 py-12">
            <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className="max-w-4xl mx-auto space-y-12"
            >
                <div className="text-center">
                    <h1 className="text-4xl font-bold mb-4">About This Project</h1>
                    <p className="text-xl text-gray-600">
                        Advanced Early Diabetes Risk Detection
                    </p>
                </div>

                <div className="card">
                    <h2 className="text-2xl font-bold mb-4">Model Architecture</h2>
                    <div className="space-y-4 text-gray-700">
                        <p>
                            This application uses a state-of-the-art <strong>Deep Belief Network (DBN)</strong> enhanced with
                            an attention mechanism for diabetes risk prediction. The model architecture includes:
                        </p>
                        <ul className="list-disc list-inside space-y-2 ml-4">
                            <li><strong>RBM Pretraining:</strong> Restricted Boltzmann Machines learn hierarchical feature representations</li>
                            <li><strong>Attention Mechanism:</strong> Identifies which features are most important for each prediction</li>
                            <li><strong>GAN Augmentation:</strong> Synthetic data generation to address class imbalance</li>
                            <li><strong>Hybrid Loss:</strong> Combination of Cross-Entropy and Focal Loss for robust training</li>
                        </ul>
                    </div>
                </div>

                <div className="grid md:grid-cols-2 gap-6">
                    <div className="card">
                        <div className="flex items-center space-x-3 mb-3">
                            <Database className="w-8 h-8 text-blue-600" />
                            <h3 className="text-xl font-bold">Dataset</h3>
                        </div>
                        <p className="text-gray-700">
                            Trained on medical diabetes dataset with 520+ patients, including symptoms, demographics, and diabetes diagnosis.
                        </p>
                    </div>

                    <div className="card">
                        <div className="flex items-center space-x-3 mb-3">
                            <LineChart className="w-8 h-8 text-blue-600" />
                            <h3 className="text-xl font-bold">Performance</h3>
                        </div>
                        <p className="text-gray-700">
                            Achieves high accuracy with F1 score {'>'} 0.80 and AUC-ROC {'>'} 0.85 on test data, validated through rigorous evaluation.
                        </p>
                    </div>

                    <div className="card">
                        <div className="flex items-center space-x-3 mb-3">
                            <Brain className="w-8 h-8 text-blue-600" />
                            <h3 className="text-xl font-bold">Explainability</h3>
                        </div>
                        <p className="text-gray-700">
                            Uses SHAP (SHapley Additive exPlanations) and attention weights to provide transparent, interpretable predictions.
                        </p>
                    </div>

                    <div className="card">
                        <div className="flex items-center space-x-3 mb-3">
                            <Shield className="w-8 h-8 text-blue-600" />
                            <h3 className="text-xl font-bold">Privacy</h3>
                        </div>
                        <p className="text-gray-700">
                            No patient data is stored. All predictions are processed locally and results are session-based only.
                        </p>
                    </div>
                </div>

                <div className="card bg-yellow-50 border-yellow-200">
                    <h3 className="text-xl font-bold mb-3 text-yellow-800">⚠️ Important Disclaimer</h3>
                    <p className="text-gray-700">
                        This application is a <strong>research prototype</strong> for educational and research purposes only.
                        It is <strong>not a medical device</strong> and should not be used as a substitute for professional
                        medical diagnosis or advice. Always consult with qualified healthcare professionals for medical decisions.
                    </p>
                </div>

                <div className="card">
                    <h2 className="text-2xl font-bold mb-4">Technology Stack</h2>
                    <div className="grid md:grid-cols-3 gap-4">
                        <div>
                            <h4 className="font-bold mb-2">Backend</h4>
                            <ul className="text-sm text-gray-600 space-y-1">
                                <li>• PyTorch</li>
                                <li>• FastAPI</li>
                                <li>• SHAP</li>
                                <li>• scikit-learn</li>
                            </ul>
                        </div>
                        <div>
                            <h4 className="font-bold mb-2">Frontend</h4>
                            <ul className="text-sm text-gray-600 space-y-1">
                                <li>• React</li>
                                <li>• TypeScript</li>
                                <li>• Tailwind CSS</li>
                                <li>• Framer Motion</li>
                            </ul>
                        </div>
                        <div>
                            <h4 className="font-bold mb-2">Deployment</h4>
                            <ul className="text-sm text-gray-600 space-y-1">
                                <li>• Docker</li>
                                <li>• docker-compose</li>
                                <li>• Uvicorn</li>
                                <li>• Vite</li>
                            </ul>
                        </div>
                    </div>
                </div>
            </motion.div>
        </div>
    );
};

export default About;
