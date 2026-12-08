import { GraduationCap, Users, BookOpen, Code, Cpu, Layers } from 'lucide-react';

export default function About() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-charcoal-800">About the Project</h1>
        <p className="text-sm text-charcoal-500">Image Enhancement Using Deep Learning Models</p>
      </div>

      {/* Project overview */}
      <div className="rounded-xl border border-charcoal-200 bg-white p-6">
        <div className="flex items-center gap-2 mb-3">
          <GraduationCap size={18} className="text-charcoal-600" />
          <h2 className="font-medium text-charcoal-800">Project Details</h2>
        </div>
        <div className="grid grid-cols-1 gap-4 text-sm md:grid-cols-2">
          <div>
            <p className="text-charcoal-500">Project Code</p>
            <p className="font-medium text-charcoal-700">22CSE65 - Project Phase 1</p>
          </div>
          <div>
            <p className="text-charcoal-500">Institution</p>
            <p className="font-medium text-charcoal-700">New Horizon College of Engineering, Bengaluru</p>
          </div>
          <div>
            <p className="text-charcoal-500">Department</p>
            <p className="font-medium text-charcoal-700">Computer Science and Engineering</p>
          </div>
          <div>
            <p className="text-charcoal-500">Project Guide</p>
            <p className="font-medium text-charcoal-700">Mr. M. Vinayaka, Assistant Professor, CSE, NHCE</p>
          </div>
        </div>
      </div>

      {/* Team */}
      <div className="rounded-xl border border-charcoal-200 bg-white p-6">
        <div className="flex items-center gap-2 mb-3">
          <Users size={18} className="text-charcoal-600" />
          <h2 className="font-medium text-charcoal-800">Team Members</h2>
        </div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          {[
            { name: 'P M Mohammed Rayyan', id: '1NH23CS177' },
            { name: 'P Madhav', id: '1NH23CS178' },
            { name: 'Preetham S', id: '1NH23CS192' },
          ].map((member) => (
            <div key={member.id} className="rounded-lg border border-charcoal-100 bg-charcoal-50 p-4">
              <p className="font-medium text-charcoal-800">{member.name}</p>
              <p className="text-xs text-charcoal-500">{member.id}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Architecture */}
      <div className="rounded-xl border border-charcoal-200 bg-white p-6">
        <div className="flex items-center gap-2 mb-3">
          <Layers size={18} className="text-charcoal-600" />
          <h2 className="font-medium text-charcoal-800">System Architecture</h2>
        </div>
        <div className="space-y-3 text-sm text-charcoal-600">
          <div>
            <p className="font-medium text-charcoal-700">Frontend</p>
            <p className="text-charcoal-500">React + Vite + TypeScript + Tailwind CSS with Lucide icons, React Router, and Axios.</p>
          </div>
          <div>
            <p className="font-medium text-charcoal-700">Backend</p>
            <p className="text-charcoal-500">Python FastAPI with Pydantic validation, SQLAlchemy ORM, SQLite database, and Uvicorn ASGI server.</p>
          </div>
          <div>
            <p className="font-medium text-charcoal-700">AI/ML Models</p>
            <ul className="ml-4 mt-1 list-disc text-charcoal-500">
              <li>SwinIR - Swin Transformer for image restoration (super-resolution, denoising, JPEG artifact removal)</li>
              <li>Real-ESRGAN (compact) - fast convolutional upscaler used for large images and 4K output</li>
              <li>U-Net family (U²-Net, pretrained) - nested U-Net for foreground/background segmentation</li>
              <li>Stable Diffusion - latent diffusion for prompt-based background generation (inpainting, or the compressed BK-SDM-Tiny model on low-memory CPUs)</li>
            </ul>
          </div>
        </div>
      </div>

      {/* Technologies */}
      <div className="rounded-xl border border-charcoal-200 bg-white p-6">
        <div className="flex items-center gap-2 mb-3">
          <Code size={18} className="text-charcoal-600" />
          <h2 className="font-medium text-charcoal-800">Technology Stack</h2>
        </div>
        <div className="flex flex-wrap gap-2">
          {['Python', 'PyTorch', 'FastAPI', 'React', 'TypeScript', 'Tailwind CSS', 'SQLAlchemy', 'SQLite', 'OpenCV', 'Pillow', 'Hugging Face Diffusers', 'Transformers', 'NumPy', 'scikit-image', 'Vite', 'Uvicorn'].map((tech) => (
            <span key={tech} className="rounded-full border border-charcoal-200 px-3 py-1 text-xs text-charcoal-600">
              {tech}
            </span>
          ))}
        </div>
      </div>

      {/* Datasets */}
      <div className="rounded-xl border border-charcoal-200 bg-white p-6">
        <div className="flex items-center gap-2 mb-3">
          <BookOpen size={18} className="text-charcoal-600" />
          <h2 className="font-medium text-charcoal-800">Datasets</h2>
        </div>
        <div className="space-y-2 text-sm text-charcoal-600">
          <p><span className="font-medium">DIV2K</span> - High-resolution image restoration and super-resolution training.</p>
          <p><span className="font-medium">DUTS / ECSSD</span> - Foreground segmentation with binary masks.</p>
          <p><span className="font-medium">BSD500</span> - Natural image processing benchmarks.</p>
          <p><span className="font-medium">SIDD</span> - Image denoising with realistic noise patterns.</p>
          <p><span className="font-medium">COCO</span> - Object and segmentation annotations.</p>
          <p className="mt-2 text-xs text-charcoal-400">Dataset sources, licensing, and attribution are documented in docs/dataset_documentation.md.</p>
        </div>
      </div>

      {/* Limitations */}
      <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
        <p className="font-medium">Known Limitations</p>
        <ul className="mt-1 ml-4 list-disc">
          <li>CPU-only environments will be significantly slower, especially for Stable Diffusion.</li>
          <li>AI models need pretrained weights (scripts/download_weights.py); without them classical fallbacks (Lanczos, non-local means, GrabCut) are used.</li>
          <li>Enlarging very small images far beyond 4× (e.g. to 4K) cannot recover real detail.</li>
          <li>Stable Diffusion is disabled by default and must be enabled in the backend .env file.</li>
          <li>Stable Diffusion background generation is an async job that may take several minutes on CPU.</li>
        </ul>
      </div>
    </div>
  );
}
