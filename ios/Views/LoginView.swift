import SwiftUI

struct LoginView: View {
    @EnvironmentObject var authService: AuthService
    @State private var email = ""
    @State private var password = ""

    var body: some View {
        VStack(spacing: 20) {
            Spacer()

            Text("Central Trading")
                .font(.system(size: 40, weight: .bold))

            Text("AI trading, chat, and code — one app.")
                .font(.subheadline)
                .foregroundColor(.secondary)

            Spacer().frame(height: 20)

            TextField("Email", text: $email)
                .textFieldStyle(.roundedBorder)
                .keyboardType(.emailAddress)
                .autocapitalization(.none)
                .padding(.horizontal)

            SecureField("Password", text: $password)
                .textFieldStyle(.roundedBorder)
                .padding(.horizontal)

            Button("Sign In") {
                authService.signInWithEmail(email, password: password)
            }
            .buttonStyle(.borderedProminent)
            .frame(maxWidth: .infinity)
            .padding(.horizontal)

            Button("Continue with Google") {
                authService.signInWithGoogle()
            }
            .buttonStyle(.bordered)
            .frame(maxWidth: .infinity)
            .padding(.horizontal)

            Spacer()
            Spacer()
        }
        .padding()
    }
}

#Preview {
    LoginView().environmentObject(AuthService())
}
