export default function PrivacyPolicy() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-charcoal-800">Privacy Policy</h1>
        <p className="text-xs text-charcoal-400">Last updated: November 2026</p>
      </div>

      <div className="rounded-xl border border-charcoal-200 bg-white p-6 space-y-6 text-sm text-charcoal-600 leading-relaxed">
        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">1. Overview</h2>
          <p>
            This Privacy Policy describes how the Image Enhancement System ("the application", "we", "us")
            collects, uses, and protects information when you use this application. This application is an
            academic project developed at New Horizon College of Engineering, Bengaluru, and is not a
            commercial product.
          </p>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">2. Data We Collect</h2>
          <ul className="ml-4 list-disc space-y-1">
            <li><span className="font-medium">Images you upload:</span> Images you submit for processing are stored temporarily on the server for the duration of the operation and for download afterward.</li>
            <li><span className="font-medium">Processing records:</span> The application stores a record of each processing operation in a local SQLite database, including the original filename, operation type, timestamp, and processing duration.</li>
            <li><span className="font-medium">No personal data:</span> We do not collect names, email addresses, phone numbers, or any personally identifiable information. No accounts or authentication are required.</li>
            <li><span className="font-medium">No tracking:</span> We do not use cookies, analytics, or third-party tracking services.</li>
          </ul>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">3. How Images Are Used</h2>
          <p>
            Uploaded images are used solely for the processing operation you request (enhancement,
            segmentation, or background editing). Images are not shared with third parties, not used for
            model training, and not transmitted to external servers. All processing occurs locally on the
            server running this application.
          </p>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">4. Data Storage</h2>
          <ul className="ml-4 list-disc space-y-1">
            <li>Uploaded images: stored in <code className="text-xs bg-charcoal-100 px-1 rounded">storage/uploads/</code></li>
            <li>Processed outputs: stored in <code className="text-xs bg-charcoal-100 px-1 rounded">storage/outputs/</code></li>
            <li>Processing history: stored in a local SQLite database file</li>
            <li>No data is transmitted to cloud services or third-party servers</li>
          </ul>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">5. Data Retention</h2>
          <p>
            Uploaded images and processed outputs remain on the server until manually deleted. You can delete
            processing history records through the History page. The server administrator is responsible for
            cleaning up temporary files. There is no automatic data expiration mechanism in this version.
          </p>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">6. Stable Diffusion and External Models</h2>
          <p>
            When Stable Diffusion is enabled, model weights are downloaded from Hugging Face Hub on first use.
            The image data you submit is processed locally and is not sent to Hugging Face or any external API
            during inference. The model weights themselves are subject to their respective licenses.
          </p>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">7. Your Rights</h2>
          <ul className="ml-4 list-disc space-y-1">
            <li>You can view all processing records on the History page.</li>
            <li>You can delete any processing record at any time.</li>
            <li>You can download and delete your processed images at any time.</li>
            <li>No account registration is required, so there is no profile data to delete.</li>
          </ul>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">8. Security</h2>
          <p>
            The application implements file validation (format, size, content), path traversal prevention,
            safe filename generation, and input validation on all API endpoints. However, this is an academic
            project and has not undergone formal security auditing. Do not use it for sensitive or confidential
            images.
          </p>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">9. Contact</h2>
          <p>
            For questions about this Privacy Policy or the application, contact the project team through the
            Department of Computer Science and Engineering, New Horizon College of Engineering, Bengaluru.
          </p>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">10. Changes to This Policy</h2>
          <p>
            This Privacy Policy may be updated as the project evolves. Changes will be reflected on this page
            with an updated revision date.
          </p>
        </section>
      </div>
    </div>
  );
}
