import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import axios from 'axios';
import { Loader2, User, FileText } from 'lucide-react';

const Predict: React.FC = () => {
    const navigate = useNavigate();
    const [loading, setLoading] = useState(false);
    const [formData, setFormData] = useState({
        Age: 45,
        Gender: 'Male',
        Polyuria: 'No',
        Polydipsia: 'Yes',
        'sudden weight loss': 'No',
        weakness: 'Yes',
        Polyphagia: 'No',
        'Genital thrush': 'No',
        'visual blurring': 'No',
        Itching: 'Yes',
        Irritability: 'No',
        'delayed healing': 'Yes',
        'partial paresis': 'No',
        'muscle stiffness': 'Yes',
        Alopecia: 'No',
        Obesity: 'Yes'
    });

    const symptoms = [
        { key: 'Polyuria', label: 'Excessive Urination (Polyuria)' },
        { key: 'Polydipsia', label: 'Excessive Thirst (Polydipsia)' },
        { key: 'sudden weight loss', label: 'Sudden Weight Loss' },
        { key: 'weakness', label: 'General Weakness' },
        { key: 'Polyphagia', label: 'Excessive Hunger (Polyphagia)' },
        { key: 'Genital thrush', label: 'Genital Thrush' },
        { key: 'visual blurring', label: 'Blurred Vision' },
        { key: 'Itching', label: 'Itching' },
        { key: 'Irritability', label: 'Irritability' },
        { key: 'delayed healing', label: 'Delayed Wound Healing' },
        { key: 'partial paresis', label: 'Partial Paralysis (Paresis)' },
        { key: 'muscle stiffness', label: 'Muscle Stiffness' },
        { key: 'Alopecia', label: 'Hair Loss (Alopecia)' },
        { key: 'Obesity', label: 'Obesity' }
    ];

    const loadPreset = (type: string) => {
        if (type === 'high') {
            setFormData({
                Age: 58,
                Gender: 'Male',
                Polyuria: 'Yes',
                Polydipsia: 'Yes',
                'sudden weight loss': 'Yes',
                weakness: 'Yes',
                Polyphagia: 'Yes',
                'Genital thrush': 'No',
                'visual blurring': 'Yes',
                Itching: 'Yes',
                Irritability: 'No',
                'delayed healing': 'Yes',
                'partial paresis': 'Yes',
                'muscle stiffness': 'Yes',
                Alopecia: 'Yes',
                Obesity: 'Yes'
            });
        } else if (type === 'low') {
            setFormData({
                Age: 28,
                Gender: 'Female',
                Polyuria: 'No',
                Polydipsia: 'No',
                'sudden weight loss': 'No',
                weakness: 'No',
                Polyphagia: 'No',
                'Genital thrush': 'No',
                'visual blurring': 'No',
                Itching: 'No',
                Irritability: 'No',
                'delayed healing': 'No',
                'partial paresis': 'No',
                'muscle stiffness': 'No',
                Alopecia: 'No',
                Obesity: 'No'
            });
        }
    };

    const handleSubmit = async (e: React.FormEvent) => {
        e.preventDefault();
        setLoading(true);

        try {
            const response = await axios.post('/api/predict', formData);
            // Store both patient data and prediction results
            sessionStorage.setItem('predictionResult', JSON.stringify(response.data));
            sessionStorage.setItem('patientData', JSON.stringify(formData));
            navigate('/results');
        } catch (error) {
            console.error('Prediction error:', error);
            alert('Failed to get prediction. Please ensure the backend is running.');
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="container mx-auto px-6 py-12">
            <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className="max-w-4xl mx-auto"
            >
                <h1 className="text-4xl font-bold mb-2 text-center">Diabetes Risk Assessment</h1>
                <p className="text-gray-600 mb-8 text-center">
                    Fill in the form below to get your personalized risk assessment
                </p>

                {/* Preset Buttons */}
                <div className="flex justify-center space-x-4 mb-8">
                    <button onClick={() => loadPreset('high')} className="btn-secondary">
                        Load High Risk Sample
                    </button>
                    <button onClick={() => loadPreset('low')} className="btn-secondary">
                        Load Low Risk Sample
                    </button>
                </div>

                {/* Form */}
                <form onSubmit={handleSubmit} className="card space-y-8">
                    {/* Demographics */}
                    <div>
                        <div className="flex items-center space-x-2 mb-4">
                            <User className="w-6 h-6 text-blue-600" />
                            <h2 className="text-2xl font-bold">Demographics</h2>
                        </div>
                        <div className="grid md:grid-cols-2 gap-6">
                            <div>
                                <label className="block text-sm font-medium mb-2">Age</label>
                                <input
                                    type="number"
                                    value={formData.Age}
                                    onChange={(e) => setFormData({ ...formData, Age: parseInt(e.target.value) })}
                                    className="input-field"
                                    min="0"
                                    max="120"
                                    required
                                />
                            </div>
                            <div>
                                <label className="block text-sm font-medium mb-2">Gender</label>
                                <select
                                    value={formData.Gender}
                                    onChange={(e) => setFormData({ ...formData, Gender: e.target.value })}
                                    className="select-field"
                                    required
                                >
                                    <option value="Male">Male</option>
                                    <option value="Female">Female</option>
                                </select>
                            </div>
                        </div>
                    </div>

                    {/* Symptoms */}
                    <div>
                        <div className="flex items-center space-x-2 mb-4">
                            <FileText className="w-6 h-6 text-blue-600" />
                            <h2 className="text-2xl font-bold">Symptoms & Health Indicators</h2>
                        </div>
                        <div className="grid md:grid-cols-2 gap-6">
                            {symptoms.map((symptom) => (
                                <div key={symptom.key}>
                                    <label className="block text-sm font-medium mb-2">{symptom.label}</label>
                                    <select
                                        value={formData[symptom.key as keyof typeof formData] as string}
                                        onChange={(e) => setFormData({ ...formData, [symptom.key]: e.target.value })}
                                        className="select-field"
                                        required
                                    >
                                        <option value="No">No</option>
                                        <option value="Yes">Yes</option>
                                    </select>
                                </div>
                            ))}
                        </div>
                    </div>

                    {/* Submit Button */}
                    <div className="flex justify-center">
                        <button
                            type="submit"
                            disabled={loading}
                            className="btn-primary px-12 py-4 text-lg disabled:opacity-50 disabled:cursor-not-allowed flex items-center space-x-2"
                        >
                            {loading ? (
                                <>
                                    <Loader2 className="w-5 h-5 animate-spin" />
                                    <span>Analyzing...</span>
                                </>
                            ) : (
                                <span>Get Prediction</span>
                            )}
                        </button>
                    </div>
                </form>
            </motion.div>
        </div>
    );
};

export default Predict;
