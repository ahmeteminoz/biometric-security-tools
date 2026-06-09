"""auth package – Face authentication and user registration."""
from .face_auth     import FaceAuthenticator, AuthResult
from .user_register import UserRegister
__all__ = ["FaceAuthenticator", "AuthResult", "UserRegister"]
