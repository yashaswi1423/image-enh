import { Link } from 'react-router-dom';

export default function NotFound() {
  return (
    <div className="flex min-h-[60vh] flex-col items-center justify-center text-center">
      <p className="text-6xl font-bold text-charcoal-300">404</p>
      <p className="mt-4 text-lg font-medium text-charcoal-700">Page not found</p>
      <p className="mt-1 text-sm text-charcoal-500">The page you are looking for does not exist or has been moved.</p>
      <Link
        to="/"
        className="mt-6 rounded-lg bg-charcoal-800 px-4 py-2 text-sm font-medium text-white hover:bg-charcoal-700"
      >
        Back to Dashboard
      </Link>
    </div>
  );
}
