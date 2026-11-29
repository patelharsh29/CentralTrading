import Foundation
import Combine

/// Mock auth for now. Swap the bodies of these methods for real Firebase/Auth0
/// SDK calls when the backend is ready — the interface stays the same.
final class AuthService: ObservableObject {
    @Published var isLoggedIn: Bool = false
    @Published var currentUser: User?

    func signInWithGoogle() {
        // TODO: replace with GoogleSignIn SDK + Firebase Auth credential exchange
        currentUser = User(
            id: "mock-google-uid",
            email: "user@gmail.com",
            displayName: "Google User",
            subscriptionTierId: "free",
            isMasterUser: false,
            customFeeOverridePercent: nil
        )
        isLoggedIn = true
    }

    func signInWithEmail(_ email: String, password: String) {
        // TODO: replace with real backend call (POST /auth/login)
        currentUser = User(
            id: "mock-email-uid",
            email: email,
            displayName: email.components(separatedBy: "@").first ?? "User",
            subscriptionTierId: "free",
            isMasterUser: false,
            customFeeOverridePercent: nil
        )
        isLoggedIn = true
    }

    func signOut() {
        currentUser = nil
        isLoggedIn = false
    }
}
