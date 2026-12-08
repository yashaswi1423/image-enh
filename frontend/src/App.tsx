import { Routes, Route } from 'react-router-dom';
import Layout from './layouts/Layout';
import Dashboard from './pages/Dashboard';
import Enhancement from './pages/Enhancement';
import BackgroundRemoval from './pages/BackgroundRemoval';
import BackgroundEditor from './pages/BackgroundEditor';
import CompleteWorkflow from './pages/CompleteWorkflow';
import History from './pages/History';
import ModelInfo from './pages/ModelInfo';
import Evaluation from './pages/Evaluation';
import Settings from './pages/Settings';
import About from './pages/About';
import PrivacyPolicy from './pages/PrivacyPolicy';
import TermsAndConditions from './pages/TermsAndConditions';
import NotFound from './pages/NotFound';

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route path="/" element={<Dashboard />} />
        <Route path="/enhancement" element={<Enhancement />} />
        <Route path="/background-removal" element={<BackgroundRemoval />} />
        <Route path="/background-editor" element={<BackgroundEditor />} />
        <Route path="/workflow" element={<CompleteWorkflow />} />
        <Route path="/history" element={<History />} />
        <Route path="/models" element={<ModelInfo />} />
        <Route path="/evaluation" element={<Evaluation />} />
        <Route path="/settings" element={<Settings />} />
        <Route path="/about" element={<About />} />
        <Route path="/privacy" element={<PrivacyPolicy />} />
        <Route path="/terms" element={<TermsAndConditions />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}
