export default function TermsAndConditions() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-charcoal-800">Terms and Conditions</h1>
        <p className="text-xs text-charcoal-400">Last updated: November 2026</p>
      </div>

      <div className="rounded-xl border border-charcoal-200 bg-white p-6 space-y-6 text-sm text-charcoal-600 leading-relaxed">
        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">1. Acceptance of Terms</h2>
          <p>
            By using the Image Enhancement System ("the application"), you agree to these Terms and Conditions.
            If you do not agree with any part of these terms, do not use the application.
          </p>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">2. Nature of the Application</h2>
          <p>
            This is an academic project developed as part of Project Phase 1 (22CSE65) at New Horizon College
            of Engineering, Bengaluru, Department of Computer Science and Engineering. It is not a commercial
            product, not a SaaS offering, and not intended for production use. It is provided for educational
            and demonstration purposes only.
          </p>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">3. Acceptable Use</h2>
          <ul className="ml-4 list-disc space-y-1">
            <li>You may upload images for enhancement, segmentation, and background editing.</li>
            <li>You may download and use processed images for educational and academic purposes.</li>
            <li>You may not use the application to process images that you do not have the right to use.</li>
            <li>You may not use the application for any illegal or harmful purpose.</li>
            <li>You may not attempt to disrupt, overload, or gain unauthorized access to the server.</li>
          </ul>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">4. Intellectual Property</h2>
          <p>
            The application source code is the work of the project team. The deep learning models used
            (SwinIR, U-Net, Stable Diffusion) are subject to their respective licenses:
          </p>
          <ul className="ml-4 list-disc space-y-1 mt-2">
            <li>SwinIR: Apache License 2.0 (Jingyun Liang et al.)</li>
            <li>U-Net: The architecture is based on Ronneberger et al. (2015); training code is original.</li>
            <li>Stable Diffusion: CreativeML Open RAIL-M License (RunwayML checkpoint)</li>
            <li>Dataset licenses (DIV2K, DUTS, COCO, etc.) are documented in the project documentation.</li>
          </ul>
          <p className="mt-2">
            You retain ownership of the images you upload. Processed outputs are derived from your uploads
            and are yours to use, subject to the rights of the original image.
          </p>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">5. No Warranty</h2>
          <p>
            The application is provided "as is" without warranty of any kind, express or implied. The project
            team and the institution make no guarantees regarding accuracy, reliability, availability, or
            fitness for a particular purpose. Image processing results may vary and are not guaranteed to
            be correct or aesthetically acceptable.
          </p>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">6. Limitation of Liability</h2>
          <p>
            The project team, the institution, and the guide are not liable for any damages, data loss, or
            other issues arising from the use of this application. You use it at your own risk. Since this
            is an academic project, no support or service-level agreement is provided.
          </p>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">7. Model Limitations</h2>
          <ul className="ml-4 list-disc space-y-1">
            <li>SwinIR requires specific pretrained checkpoints for each task. Without the correct checkpoint, the model produces invalid output.</li>
            <li>U-Net requires a trained checkpoint for accurate segmentation. With untrained weights, segmentation results are not meaningful.</li>
            <li>Stable Diffusion is disabled by default and requires significant computational resources. On CPU-only systems, inference may take several minutes per image.</li>
            <li>The application does not fabricate evaluation results. Metrics are only shown when actual ground-truth data is available.</li>
          </ul>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">8. Changes to These Terms</h2>
          <p>
            These Terms and Conditions may be updated as the project evolves. Continued use of the application
            after changes constitutes acceptance of the updated terms.
          </p>
        </section>

        <section>
          <h2 className="font-medium text-charcoal-800 mb-2">9. Governing Law</h2>
          <p>
            This project is developed in Bengaluru, Karnataka, India. Any disputes shall be interpreted
            under applicable Indian law.
          </p>
        </section>
      </div>
    </div>
  );
}
