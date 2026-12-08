import { Outlet, NavLink, Link } from 'react-router-dom';
import { useState } from 'react';
import {
  LayoutDashboard,
  Wand2,
  Scissors,
  ImagePlus,
  Workflow,
  History as HistoryIcon,
  Cpu,
  BarChart3,
  Settings as SettingsIcon,
  Info,
  Menu,
  X,
} from 'lucide-react';

const navItems = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/enhancement', label: 'Enhancement', icon: Wand2 },
  { to: '/background-removal', label: 'Background Removal', icon: Scissors },
  { to: '/background-editor', label: 'AI Background Editor', icon: ImagePlus },
  { to: '/workflow', label: 'Complete Workflow', icon: Workflow },
  { to: '/history', label: 'History', icon: HistoryIcon },
  { to: '/models', label: 'Model Info', icon: Cpu },
  { to: '/evaluation', label: 'Evaluation', icon: BarChart3 },
  { to: '/settings', label: 'Settings', icon: SettingsIcon },
  { to: '/about', label: 'About Project', icon: Info },
];

export default function Layout() {
  const [sidebarOpen, setSidebarOpen] = useState(false);

  return (
    <div className="flex min-h-screen bg-charcoal-50">
      {/* Sidebar - desktop */}
      <aside
        className={`fixed inset-y-0 left-0 z-30 w-64 border-r border-charcoal-200 bg-white transition-transform duration-200 ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'
        }`}
      >
        <div className="flex h-16 items-center gap-2 border-b border-charcoal-200 px-6">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-charcoal-800 text-white text-sm font-bold">
            IE
          </div>
          <div>
            <p className="text-sm font-semibold text-charcoal-800">Image Enhancement</p>
            <p className="text-xs text-charcoal-500">Deep Learning System</p>
          </div>
        </div>
        <nav className="space-y-1 overflow-y-auto px-3 py-4" style={{ maxHeight: 'calc(100vh - 4rem - 60px)' }}>
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === '/'}
                onClick={() => setSidebarOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm transition-colors ${
                    isActive
                      ? 'bg-charcoal-800 text-white'
                      : 'text-charcoal-600 hover:bg-charcoal-100 hover:text-charcoal-800'
                  }`
                }
              >
                <Icon size={18} />
                {item.label}
              </NavLink>
            );
          })}
        </nav>
        {/* Footer links in sidebar */}
        <div className="absolute bottom-0 left-0 right-0 border-t border-charcoal-100 px-6 py-3">
          <div className="flex gap-3 text-xs text-charcoal-400">
            <Link to="/privacy" className="hover:text-charcoal-600">Privacy</Link>
            <Link to="/terms" className="hover:text-charcoal-600">Terms</Link>
          </div>
        </div>
      </aside>

      {/* Overlay for mobile */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-20 bg-black/30 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Main content */}
      <div className="flex min-h-screen flex-1 flex-col lg:ml-64">
        {/* Top bar - mobile */}
        <header className="flex h-16 shrink-0 items-center gap-4 border-b border-charcoal-200 bg-white px-4 lg:hidden">
          <button
            onClick={() => setSidebarOpen(!sidebarOpen)}
            className="rounded-lg p-2 text-charcoal-600 hover:bg-charcoal-100"
            aria-label="Toggle navigation"
          >
            {sidebarOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
          <p className="text-sm font-semibold text-charcoal-800">Image Enhancement System</p>
        </header>

        <main className="flex-1 p-4 lg:p-8">
          <Outlet />
        </main>

        {/* Footer */}
        <footer className="shrink-0 border-t border-charcoal-200 bg-white px-4 py-4 lg:px-8">
          <div className="flex flex-col items-center justify-between gap-2 text-xs text-charcoal-400 sm:flex-row">
            <p>Image Enhancement System - Academic Project, NHCE</p>
            <div className="flex gap-4">
              <Link to="/privacy" className="hover:text-charcoal-600">Privacy Policy</Link>
              <Link to="/terms" className="hover:text-charcoal-600">Terms and Conditions</Link>
            </div>
          </div>
        </footer>
      </div>
    </div>
  );
}
